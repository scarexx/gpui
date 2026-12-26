use std::{
    cell::RefCell,
    env,
    ffi::OsStr,
    os::unix::ffi::OsStrExt as _,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
#[cfg(any(feature = "wayland", feature = "x11"))]
use std::{ffi::OsString, fs::File, os::fd::AsFd, time::Duration};
#[cfg(feature = "wayland")]
use std::{io::Read as _, os::fd::AsRawFd};

#[cfg(any(feature = "wayland", feature = "x11"))]
use anyhow::ensure;
use anyhow::{Context as _, anyhow};
#[cfg(any(feature = "wayland", feature = "x11"))]
use ashpd::desktop::{
    Request,
    inhibit::{InhibitFlags, InhibitOptions, InhibitProxy},
};
use calloop::{EventLoop, LoopHandle, LoopSignal, channel::Sender};
use futures::{StreamExt as _, channel::oneshot};
use gpui_util::{ResultExt as _, new_std_command};
#[cfg(any(feature = "wayland", feature = "x11"))]
use smallvec::SmallVec;
#[cfg(any(feature = "wayland", feature = "x11"))]
use url::Url;
#[cfg(any(feature = "wayland", feature = "x11"))]
use xkbcommon::xkb::{self, Keycode, Keysym, State};

use crate::linux::{
    Backend, DisplayConnection, LinuxDispatcher, PriorityQueueCalloopReceiver, fallback_backend,
    select_backend,
    system_notifications::{AppIdentity, SystemNotificationState},
    url_scheme,
};
use gpui::{
    ActivityGuard, AnyWindowHandle, ClipboardImagePreferences, ClipboardItem, ClipboardKind,
    CursorStyle, ForegroundExecutor, GraphicalEnvironment, HeadlessWindows, PathPromptOptions,
    Platform, PlatformCallbacks, PlatformDisplay, PlatformKeyboardLayout, PlatformTextSystem,
    PlatformWindow, PowerMode, Result, RunnableVariant, Task, WindowAppearance, WindowButtonLayout,
    WindowParams, WindowingModes, WindowingRequest,
};
#[cfg(any(feature = "wayland", feature = "x11"))]
use gpui::{
    BackgroundExecutor, ClickCounter, FileDropEvent, HeldButtons, Modifiers, MouseButton, Pixels,
    PlatformInput, Point, TouchPhase, WindowId, px,
};

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) const SCROLL_LINES: f32 = 3.0;

// Values match the defaults on GTK.
// Taken from https://github.com/GNOME/gtk/blob/main/gtk/gtksettings.c#L320
#[cfg(any(feature = "wayland", feature = "x11"))]
const DOUBLE_CLICK_INTERVAL: Duration = Duration::from_millis(400);
#[cfg(any(feature = "wayland", feature = "x11"))]
const DOUBLE_CLICK_DISTANCE: Pixels = px(5.0);
const CREDENTIAL_KEY_ATTRIBUTE: &str = "credential-key";

#[cfg(any(feature = "wayland", feature = "x11"))]
const FILE_PICKER_PORTAL_MISSING: &str =
    "Couldn't open file picker due to missing xdg-desktop-portal implementation.";

#[cfg(any(feature = "wayland", feature = "x11"))]
fn file_picker_response_was_cancelled(error: &ashpd::Error) -> bool {
    matches!(
        error,
        ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)
    )
}

/// A system power change, forwarded from D-Bus to the client's event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(all(target_os = "linux", any(feature = "wayland", feature = "x11"))),
    allow(dead_code)
)]
pub(crate) enum SystemPowerEvent {
    Sleep,
    Wake,
    ModeChanged(PowerMode),
}

pub(crate) type LinuxTextSystem = cfg_select! {
    feature = "text-system" => crate::linux::BackgroundTextSystem,
    _ => gpui::NoopTextSystem,
};

/// What a double click on a title bar that the app draws does to its window.
#[cfg(any(feature = "wayland", feature = "x11"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TitlebarDoubleClick {
    /// Maximizes it, or restores it.
    #[default]
    Maximize,
    Minimize,
    Nothing,
}

#[cfg(any(feature = "wayland", feature = "x11"))]
impl TitlebarDoubleClick {
    /// Reads `action-double-click-titlebar` of the desktop's window manager. The other ways to
    /// maximize, such as `toggle-maximize-vertically`, maximize here. Lowering the window and
    /// opening its menu aren't done here.
    pub(crate) fn parse(action: &str) -> Self {
        match action {
            "minimize" => Self::Minimize,
            "none" | "lower" | "menu" => Self::Nothing,
            _ => Self::Maximize,
        }
    }
}

pub(crate) struct LinuxCommon {
    pub(crate) foreground_executor: ForegroundExecutor,
    pub(crate) text_system: Arc<LinuxTextSystem>,
    /// The desktop's light or dark choice.
    pub(crate) appearance: WindowAppearance,
    /// The app's own choice, which its windows follow instead of the desktop's.
    pub(crate) appearance_override: Option<WindowAppearance>,
    pub(crate) auto_hide_scrollbars: bool,
    pub(crate) button_layout: WindowButtonLayout,
    #[cfg(any(feature = "wayland", feature = "x11"))]
    pub(crate) titlebar_double_click: TitlebarDoubleClick,
    pub(crate) text_scale_factor: f32,
    pub(crate) callbacks: Rc<PlatformCallbacks>,
    pub(crate) signal: LoopSignal,
    app_identity: Option<AppIdentity>,
    pub(crate) system_notifications: SystemNotificationState,
    #[cfg_attr(
        not(all(target_os = "linux", any(feature = "wayland", feature = "x11"))),
        allow(dead_code)
    )]
    power_sender: Sender<SystemPowerEvent>,
    /// Listens for logind's sleep and wake signals once a sleep or wake callback is registered.
    #[cfg(all(target_os = "linux", any(feature = "wayland", feature = "x11")))]
    power_event_listener: Option<Task<()>>,
    power_mode: PowerMode,
    #[cfg(any(feature = "wayland", feature = "x11"))]
    power_mode_listener: Option<Task<()>>,
    /// Runs after each foreground runnable and power event of [`LinuxCommon::register_sources`].
    ///
    /// X11 uses this to handle events that a runnable's requests read into xcb's queue, where
    /// they would not wake the event loop.
    pub(crate) after_runnable: Option<Rc<dyn Fn()>>,
    /// Runs when the computer wakes up, to upload again what the GPU lost while it slept.
    pub(crate) after_wake: Option<Rc<dyn Fn()>>,
}

impl LinuxCommon {
    /// The appearance that the windows have: the app's choice, or else the desktop's.
    pub(crate) fn window_appearance(&self) -> WindowAppearance {
        self.appearance_override.unwrap_or(self.appearance)
    }

    pub(crate) fn new(
        signal: LoopSignal,
    ) -> (
        Self,
        PriorityQueueCalloopReceiver<RunnableVariant>,
        calloop::channel::Channel<SystemPowerEvent>,
    ) {
        let (main_sender, main_receiver) = PriorityQueueCalloopReceiver::new();
        let (power_sender, power_receiver) = calloop::channel::channel();

        let text_system = Arc::new(cfg_select! {
            all(target_os = "linux", not(target_env = "ohos"), feature = "text-system") => LinuxTextSystem::new("sans-serif"),
            feature = "text-system" => LinuxTextSystem::new("IBM Plex Sans"),
            _ => LinuxTextSystem::new(),
        });

        let dispatcher = Arc::new(LinuxDispatcher::new(main_sender));

        let foreground_executor = ForegroundExecutor::new(dispatcher);

        let common = LinuxCommon {
            foreground_executor,
            text_system,
            appearance: WindowAppearance::Light,
            appearance_override: None,
            auto_hide_scrollbars: false,
            button_layout: WindowButtonLayout::linux_default(),
            #[cfg(any(feature = "wayland", feature = "x11"))]
            titlebar_double_click: TitlebarDoubleClick::default(),
            text_scale_factor: 1.0,
            callbacks: Rc::default(),
            signal,
            app_identity: None,
            system_notifications: SystemNotificationState::new(),
            power_sender,
            #[cfg(all(target_os = "linux", any(feature = "wayland", feature = "x11")))]
            power_event_listener: None,
            power_mode: PowerMode::Unknown,
            #[cfg(any(feature = "wayland", feature = "x11"))]
            power_mode_listener: None,
            after_runnable: None,
            after_wake: None,
        };

        (common, main_receiver, power_receiver)
    }

    pub(crate) fn start_power_listener(&mut self) {
        #[cfg(all(target_os = "linux", any(feature = "wayland", feature = "x11")))]
        if self.power_event_listener.is_none() {
            let power_sender = self.power_sender.clone();
            let executor = self.foreground_executor.background_executor();
            self.power_event_listener = Some(executor.spawn(async move {
                if let Err(error) = listen_for_system_power_events(power_sender).await {
                    log::debug!("failed to listen for system sleep/wake events: {error:?}");
                }
            }));
        }
    }

    /// Registers the foreground executor and power listener on a loop shared with display clients.
    ///
    /// Foreground runnables run as idle callbacks, after the loop has dispatched all pending events.
    pub(crate) fn register_sources(
        common: &Rc<RefCell<Self>>,
        loop_handle: &calloop::LoopHandle<'static, ()>,
        main_receiver: PriorityQueueCalloopReceiver<RunnableVariant>,
        power_receiver: calloop::channel::Channel<SystemPowerEvent>,
    ) -> anyhow::Result<()> {
        loop_handle
            .insert_source(main_receiver, {
                let loop_handle = loop_handle.clone();
                let common = common.clone();
                move |event, _, _| {
                    if let calloop::channel::Event::Msg(runnable) = event {
                        let common = common.clone();
                        loop_handle.insert_idle(move |_| {
                            let location = runnable.metadata().location;
                            let spawned = runnable.metadata().spawned;
                            gpui::profiler::update_running_task(spawned, location);
                            runnable.run();
                            gpui::profiler::save_task_timing();
                            LinuxCommon::run_after_runnable(&common);
                        });
                    }
                }
            })
            .map_err(|error| anyhow!("failed to register foreground executor: {error}"))?;
        loop_handle
            .insert_source(power_receiver, {
                let common = common.clone();
                move |event, _, _| {
                    if let calloop::channel::Event::Msg(event) = event {
                        LinuxCommon::handle_system_power_event(&common, event);
                        LinuxCommon::run_after_runnable(&common);
                    }
                }
            })
            .map_err(|error| anyhow!("failed to register power listener: {error}"))?;
        Ok(())
    }

    fn run_after_runnable(common: &RefCell<Self>) {
        let after_runnable = common.borrow().after_runnable.clone();
        if let Some(after_runnable) = after_runnable {
            after_runnable();
        }
    }

    /// Runs the app's power callback, without `common` borrowed, since the callback
    /// can call back into the platform.
    fn handle_system_power_event(common: &RefCell<Self>, event: SystemPowerEvent) {
        if let SystemPowerEvent::ModeChanged(mode) = event {
            let mut common = common.borrow_mut();
            if common.power_mode == mode {
                return;
            }
            common.power_mode = mode;
        }
        if event == SystemPowerEvent::Wake {
            let after_wake = common.borrow().after_wake.clone();
            if let Some(after_wake) = after_wake {
                after_wake();
            }
        }
        let callbacks = common.borrow().callbacks.clone();
        let slot = match event {
            SystemPowerEvent::Sleep => &callbacks.system_sleep,
            SystemPowerEvent::Wake => &callbacks.system_wake,
            SystemPowerEvent::ModeChanged(_) => &callbacks.power_mode_change,
        };
        slot.with(|callback| callback());
    }
}

#[cfg(all(target_os = "linux", any(feature = "wayland", feature = "x11")))]
async fn listen_for_system_power_events(
    power_sender: Sender<SystemPowerEvent>,
) -> anyhow::Result<()> {
    use futures::StreamExt as _;

    let connection = ashpd::zbus::Connection::system().await?;
    let proxy = ashpd::zbus::Proxy::new(
        &connection,
        "org.freedesktop.login1",
        "/org/freedesktop/login1",
        "org.freedesktop.login1.Manager",
    )
    .await?;
    let mut sleep_events = proxy.receive_signal("PrepareForSleep").await?;

    while let Some(message) = sleep_events.next().await {
        let event = if message.body().deserialize::<bool>()? {
            SystemPowerEvent::Sleep
        } else {
            SystemPowerEvent::Wake
        };
        power_sender.send(event).ok();
    }

    Ok(())
}

/// GPUI's platform for Linux and FreeBSD.
///
/// One event loop serves the whole process. The foreground executor and power listener are
/// registered on it once, and the current [`DisplayConnection`] adds and removes its own sources
/// as the app switches between the display modes it allows.
pub(crate) struct LinuxPlatform {
    common: Rc<RefCell<LinuxCommon>>,
    /// The event loop, until `run` takes it.
    event_loop: RefCell<Option<EventLoop<'static, ()>>>,
    loop_handle: LoopHandle<'static, ()>,
    connection: RefCell<DisplayConnection>,
    clipboard_image_preferences: RefCell<ClipboardImagePreferences>,
    allowed_modes: WindowingModes,
    /// The mode to start in, applied when `run` starts. Windowed in the process's own
    /// environment when unset.
    initial_windowing: RefCell<Option<WindowingRequest>>,
    /// Taken by the connection made when `run` starts.
    startup_environment: RefCell<Option<StartupEnvironment>>,
    /// A requested switch waiting for the event loop to apply it.
    pending_mode: RefCell<Option<WindowingRequest>>,
    transition_waiter: RefCell<Option<oneshot::Sender<anyhow::Result<()>>>>,
}

/// What a Wayland connection made at startup may use from this process's environment.
///
/// Both are taken from the environment when the platform is created, before it starts any
/// threads, and are only meaningful for the connection made then.
#[derive(Default)]
struct StartupEnvironment {
    #[cfg(feature = "wayland")]
    activation_token: Option<String>,
    /// The socket `WAYLAND_SOCKET` names: a connection to the compositor that the process which
    /// started us already opened.
    #[cfg(feature = "wayland")]
    wayland_socket: Option<std::os::unix::net::UnixStream>,
}

/// Sets or removes a variable in this process's environment, which programs that we launch
/// inherit.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) fn change_environment(name: &str, value: Option<&str>) {
    // SAFETY: `LinuxPlatform::new` calls this before it starts any threads.
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}

fn headless_connection(common: &RefCell<LinuxCommon>) -> DisplayConnection {
    DisplayConnection::Headless(HeadlessWindows::new(
        common.borrow().foreground_executor.clone(),
    ))
}

impl LinuxPlatform {
    /// Creates the platform, headless until `run` connects it in its initial mode.
    pub(crate) fn new(allowed_modes: WindowingModes) -> Self {
        #[cfg(any(feature = "wayland", feature = "x11"))]
        if let Some((name, value)) = gpui_renderer_wgpu::vulkan_driver_filter() {
            change_environment(name, Some(value));
        }
        let startup = StartupEnvironment {
            #[cfg(feature = "wayland")]
            activation_token: crate::linux::take_startup_activation_token_from_environment(),
            #[cfg(feature = "wayland")]
            wayland_socket: crate::linux::take_wayland_socket_from_environment(),
        };
        let event_loop = EventLoop::try_new().expect("failed to create Linux event loop");
        let (common, main_receiver, power_receiver) = LinuxCommon::new(event_loop.get_signal());
        let common = Rc::new(RefCell::new(common));
        let connection = headless_connection(&common);
        let loop_handle = event_loop.handle();
        LinuxCommon::register_sources(&common, &loop_handle, main_receiver, power_receiver)
            .expect("failed to register Linux event sources");
        Self {
            common,
            event_loop: RefCell::new(Some(event_loop)),
            loop_handle,
            connection: RefCell::new(connection),
            clipboard_image_preferences: RefCell::default(),
            allowed_modes,
            initial_windowing: RefCell::new(None),
            startup_environment: RefCell::new(Some(startup)),
            pending_mode: RefCell::new(None),
            transition_waiter: RefCell::new(None),
        }
    }

    /// Creates a platform that is already connected to the display server the process
    /// environment names, for opening windows without calling `run`.
    ///
    /// # Panics
    ///
    /// Panics if the environment names no supported display server or it can't be reached.
    #[cfg(feature = "test-support")]
    pub(crate) fn connected_for_visual_test() -> Self {
        let platform = Self::new(WindowingModes::WAYLAND | WindowingModes::X11);
        platform.connect_initially();
        platform
    }

    /// Connects in the initial mode, before the app finishes launching.
    ///
    /// # Panics
    ///
    /// Panics if the allowed modes don't allow the initial mode, or if its display server can't
    /// be reached, since the app can't start. A windowed initial mode whose environment names no
    /// allowed display server starts headless when that's allowed.
    fn connect_initially(&self) {
        self.connect_initially_with(GraphicalEnvironment::detect);
    }

    fn connect_initially_with(&self, detect_environment: impl FnOnce() -> GraphicalEnvironment) {
        // Dropped unused when starting headless or with an explicit windowing request,
        // closing any inherited `WAYLAND_SOCKET`.
        let startup = self
            .startup_environment
            .borrow_mut()
            .take()
            .unwrap_or_default();
        let (request, startup, detected) = match self.initial_windowing.borrow_mut().take() {
            Some(request) => (
                request,
                StartupEnvironment {
                    #[cfg(feature = "wayland")]
                    activation_token: startup.activation_token,
                    #[cfg(feature = "wayland")]
                    wayland_socket: None,
                },
                false,
            ),
            None => (
                WindowingRequest::Windowed(detect_environment()),
                startup,
                true,
            ),
        };
        // A socket that the parent opened is used up by one attempt, and was chosen on purpose.
        #[cfg(feature = "wayland")]
        let may_fall_back = detected && startup.wayland_socket.is_none();
        #[cfg(not(feature = "wayland"))]
        let may_fall_back = detected;
        let backend = match &request {
            WindowingRequest::Headless => None,
            WindowingRequest::Windowed(environment) => {
                #[cfg(feature = "wayland")]
                let selected = (self.allowed_modes.contains(WindowingModes::WAYLAND)
                    && startup.wayland_socket.is_some())
                .then_some(Backend::Wayland)
                .or_else(|| select_backend(self.allowed_modes, environment));
                #[cfg(not(feature = "wayland"))]
                let selected = select_backend(self.allowed_modes, environment);
                selected.map(|backend| (backend, environment))
            }
        };
        match backend {
            Some((backend, environment)) => {
                let connection = self
                    .connect_with_fallback(backend, environment, startup, may_fall_back)
                    .unwrap_or_else(|error| panic!("{error:#}"));
                self.replace_connection(connection);
            }
            None => assert!(
                self.allowed_modes.contains(WindowingModes::HEADLESS),
                "{:?} does not allow starting headless, and no allowed display server was given",
                self.allowed_modes
            ),
        }
    }

    fn with_common<R>(&self, function: impl FnOnce(&mut LinuxCommon) -> R) -> R {
        function(&mut self.common.borrow_mut())
    }

    /// Connects to the display server `backend` in `environment`.
    ///
    /// `startup` is only given for the connection made when the platform is created.
    #[cfg_attr(
        not(feature = "wayland"),
        allow(
            unused_variables,
            reason = "only Wayland uses the startup environment, and without a display backend \
                      `Backend` has no variants"
        )
    )]
    fn connect(
        &self,
        backend: Backend,
        environment: &GraphicalEnvironment,
        startup: StartupEnvironment,
    ) -> anyhow::Result<DisplayConnection> {
        let loop_handle = self.loop_handle.clone();
        let common = self.common.clone();
        match backend {
            #[cfg(feature = "wayland")]
            Backend::Wayland => {
                let activation_token = environment
                    .activation_token
                    .clone()
                    .or(startup.activation_token);
                Ok(DisplayConnection::Wayland(
                    crate::linux::WaylandConnection::attach(
                        loop_handle,
                        common,
                        environment,
                        startup.wayland_socket,
                        activation_token,
                    )?,
                ))
            }
            #[cfg(feature = "x11")]
            Backend::X11 => Ok(DisplayConnection::X11(crate::linux::X11Connection::attach(
                loop_handle,
                common,
                environment,
            )?)),
        }
    }

    fn connect_with_fallback(
        &self,
        backend: Backend,
        environment: &GraphicalEnvironment,
        startup: StartupEnvironment,
        may_fall_back: bool,
    ) -> anyhow::Result<DisplayConnection> {
        let error = match self.connect(backend, environment, startup) {
            Ok(connection) => return Ok(connection),
            Err(error) => error,
        };
        let Some(fallback) =
            fallback_backend(self.allowed_modes, environment, backend).filter(|_| may_fall_back)
        else {
            return Err(error);
        };
        log::warn!("{error:#}, trying the other display server");
        self.connect(fallback, environment, StartupEnvironment::default())
            .map_err(|second| anyhow!("{error:#}\n{second:#}"))
    }

    /// Installs `connection`, then drops the previous one outside the borrow, since dropping a
    /// connection can call back into the platform.
    fn replace_connection(&self, connection: DisplayConnection) {
        let previous = std::mem::replace(&mut *self.connection.borrow_mut(), connection);
        drop(previous);
        // The app caches the keyboard layout and the displays, which belong to
        // the connection.
        let callbacks = self.callbacks();
        callbacks.keyboard_layout_change.with(|callback| callback());
        callbacks.displays_changed.with(|callback| callback());
    }

    /// Applies a pending switch.
    ///
    /// Runs between event-loop iterations, so no event source is mid-dispatch when the
    /// connection's sources are added or removed.
    fn apply_pending_mode(&self) {
        let Some(mode) = self.pending_mode.borrow_mut().take() else {
            return;
        };
        let waiter = self.transition_waiter.borrow_mut().take();
        // `request_mode` rejects open windows, but one can be opened before this runs.
        let result = if self.connection.borrow().has_windows() {
            Err(anyhow!("a window was opened while switching display modes"))
        } else {
            match mode {
                WindowingRequest::Headless => {
                    self.replace_connection(headless_connection(&self.common));
                    Ok(())
                }
                WindowingRequest::Windowed(environment) => {
                    select_backend(self.allowed_modes, &environment)
                        .context("the environment names no allowed Wayland or X11 display server")
                        .and_then(|backend| {
                            self.connect_with_fallback(
                                backend,
                                &environment,
                                StartupEnvironment::default(),
                                true,
                            )
                        })
                        .map(|connection| self.replace_connection(connection))
                }
            }
        };
        if let Some(waiter) = waiter {
            waiter.send(result).ok();
        }
    }

    /// Validates a requested switch, then leaves it for the event loop to apply.
    fn request_mode(&self, mode: WindowingRequest) -> Task<anyhow::Result<()>> {
        if self.pending_mode.borrow().is_some() {
            return Task::ready(Err(anyhow!(
                "a display mode transition is already in progress"
            )));
        }
        let is_headless = self.connection.borrow().is_headless();
        match &mode {
            WindowingRequest::Headless
                if !self.allowed_modes.contains(WindowingModes::HEADLESS) =>
            {
                return Task::ready(Err(anyhow!(
                    "{:?} does not allow headless mode",
                    self.allowed_modes
                )));
            }
            WindowingRequest::Headless if is_headless => {
                return Task::ready(Err(anyhow!("already headless")));
            }
            WindowingRequest::Headless => {}
            WindowingRequest::Windowed(_) if !is_headless => {
                return Task::ready(Err(anyhow!(
                    "already windowed ({}); switch to headless mode first",
                    self.connection.borrow().compositor_name()
                )));
            }
            WindowingRequest::Windowed(environment) => {
                if select_backend(self.allowed_modes, environment).is_none() {
                    return Task::ready(Err(anyhow!(
                        "the environment names no display server that {:?} allows",
                        self.allowed_modes
                    )));
                }
            }
        }
        let (sender, receiver) = oneshot::channel();
        self.transition_waiter.borrow_mut().replace(sender);
        *self.pending_mode.borrow_mut() = Some(mode);
        // The wakeup persists until the loop next polls, so a request made before `run` starts is
        // applied after its first iteration.
        self.common.borrow().signal.wakeup();
        self.common.borrow().foreground_executor.spawn(async move {
            receiver
                .await
                .map_err(|_| anyhow!("display mode transition was canceled"))
                .and_then(|result| result)
        })
    }
}

impl Drop for LinuxPlatform {
    fn drop(&mut self) {
        // Drop the connection before waiting for clipboard handovers without running callbacks.
        let previous = std::mem::replace(
            &mut *self.connection.borrow_mut(),
            headless_connection(&self.common),
        );
        drop(previous);
        #[cfg(feature = "x11")]
        crate::linux::wait_for_clipboard_handovers();
    }
}

/// The local file that a file dialog returned, or `None` for a location that isn't one.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn file_picker_path(uri: &ashpd::Uri) -> Option<PathBuf> {
    let url = Url::parse(uri.as_str()).ok()?;
    // `Url::to_file_path` ignores the scheme and would turn `trash:///a.txt` into `/a.txt`.
    (url.scheme() == "file" && !url.path().contains("%00"))
        .then(|| url.to_file_path().ok())
        .flatten()
}

impl Platform for LinuxPlatform {
    fn platform_info(&self) -> gpui::PlatformInfo {
        gpui::PlatformInfo {
            os: std::cfg_select! {
                target_os = "freebsd" => gpui::OperatingSystem::FreeBsd,
                target_os = "illumos" => gpui::OperatingSystem::Illumos,
                target_os = "linux" => gpui::OperatingSystem::Linux,
            },
            target: gpui::PlatformTarget::Native,
        }
    }

    fn foreground_executor(&self) -> ForegroundExecutor {
        self.with_common(|common| common.foreground_executor.clone())
    }

    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.with_common(|common| common.text_system.clone())
    }

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        self.connection.borrow().keyboard_layout()
    }

    fn power_mode(&self) -> PowerMode {
        self.with_common(|common| common.power_mode)
    }

    fn on_power_mode_change(&self, callback: Box<dyn FnMut()>) {
        self.with_common(|common| {
            common.callbacks.power_mode_change.set(callback);
            #[cfg(any(feature = "wayland", feature = "x11"))]
            if common.power_mode_listener.is_none() {
                let sender = common.power_sender.clone();
                let executor = common.foreground_executor.background_executor();
                common.power_mode_listener = Some(executor.spawn(async move {
                    let result = async {
                        let connection = ashpd::zbus::Connection::system().await?;
                        crate::linux::power::monitor_power_mode(&connection, |mode| {
                            sender.send(SystemPowerEvent::ModeChanged(mode))?;
                            Ok(())
                        })
                        .await
                    }
                    .await;
                    if let Err(error) = result {
                        log::debug!("failed to monitor system power mode: {error:?}");
                    }
                }));
            }
        });
    }

    #[cfg(not(any(feature = "wayland", feature = "x11")))]
    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        Task::ready(Err(anyhow!(
            "Idle sleep prevention for {reason:?} requires a Linux windowing backend"
        )))
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        let executor = self.foreground_executor().background_executor();
        let (guard_tx, guard_rx) = oneshot::channel();
        executor
            .spawn({
                let executor = executor.clone();
                let reason = reason.to_owned();
                async move {
                    guard_tx
                        .send(inhibit_idle_sleep(reason, executor).await)
                        .ok();
                }
            })
            .detach();
        executor
            .clone()
            .spawn(async move { await_idle_sleep_prevention(guard_rx, &executor).await })
    }

    fn run(&self, on_finish_launching: Box<dyn FnOnce()>) {
        self.connect_initially();
        on_finish_launching();

        let mut event_loop = self
            .event_loop
            .borrow_mut()
            .take()
            .expect("App is already running");
        event_loop
            .run(None, &mut (), |_| self.apply_pending_mode())
            .log_err();

        if let Some(mut quit) = self.callbacks().quit.take() {
            quit();
        }
        #[cfg(feature = "x11")]
        crate::linux::wait_for_clipboard_handovers();
    }

    fn quits_after_last_window_by_default(&self) -> bool {
        true
    }

    fn quit(&self) {
        // Stop from inside the loop: `run` clears a stop requested before the loop starts, such
        // as by the launch callback.
        let signal = self.with_common(|common| common.signal.clone());
        self.foreground_executor()
            .spawn(async move { signal.stop() })
            .detach();
    }

    fn set_initial_windowing(&self, request: WindowingRequest) {
        *self.initial_windowing.borrow_mut() = Some(request);
    }

    fn request_windowing(&self, request: WindowingRequest) -> Task<anyhow::Result<()>> {
        self.request_mode(request)
    }

    fn compositor_name(&self) -> &'static str {
        self.connection.borrow().compositor_name()
    }

    fn graphical_environment(&self) -> Option<GraphicalEnvironment> {
        self.connection.borrow().graphical_environment()
    }

    fn restart(&self, binary_path: Option<PathBuf>, arguments: Vec<std::ffi::OsString>) {
        use std::os::unix::process::CommandExt as _;

        // get the process id of the current process
        let app_pid = std::process::id().to_string();
        // get the path to the executable
        let app_path = if let Some(path) = binary_path {
            path
        } else {
            match self.app_path() {
                Ok(path) => restart_program(path, env::var_os("APPIMAGE"), env::var_os("APPDIR")),
                Err(err) => {
                    log::error!("Failed to get app path: {:?}", err);
                    return;
                }
            }
        };

        log::info!("Restarting process, using app path: {:?}", app_path);

        // Script to wait for the current process to exit and then restart the app.
        // Pass dynamic values as positional parameters to avoid shell interpolation issues.
        let script = r#"
            while kill -0 "$0" 2>/dev/null; do
                # The process stays as a zombie until its parent waits for it.
                grep -q "^State:[[:space:]]*Z" "/proc/$0/status" 2>/dev/null && break
                sleep 0.1
            done

            app_path="$1"
            shift
            "$app_path" "$@"
            "#;

        #[allow(
            clippy::disallowed_methods,
            reason = "We are restarting ourselves, using std command thus is fine"
        )]
        let restart_process = new_std_command("/usr/bin/env")
            .arg("sh")
            .arg("-c")
            .arg(script)
            .arg(&app_pid)
            .arg(&app_path)
            .args(arguments)
            .process_group(0)
            .spawn();

        match restart_process {
            Ok(_) => self.quit(),
            Err(e) => log::error!("failed to spawn restart script: {:?}", e),
        }
    }

    fn activate(&self, _ignoring_other_apps: bool) {
        self.connection.borrow().activate();
    }

    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        self.connection.borrow().primary_display()
    }

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.connection.borrow().displays()
    }

    fn active_window(&self) -> Option<AnyWindowHandle> {
        self.connection.borrow().active_window()
    }

    fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        self.connection.borrow().window_stack()
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        options: WindowParams,
    ) -> anyhow::Result<Box<dyn PlatformWindow>> {
        let appearance = self.window_appearance();
        self.connection
            .borrow()
            .open_window(handle, options, appearance)
    }

    fn open_url(&self, url: &str) {
        self.connection.borrow().open_uri(url);
    }

    fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        let (done_tx, done_rx) = oneshot::channel();

        #[cfg(not(any(feature = "wayland", feature = "x11")))]
        let _ = (done_tx.send(Ok(None)), options);

        #[cfg(any(feature = "wayland", feature = "x11"))]
        let identifier = self.connection.borrow().window_identifier();

        #[cfg(any(feature = "wayland", feature = "x11"))]
        self.foreground_executor()
            .spawn(async move {
                let title = if options.directories {
                    "Open Folder"
                } else {
                    "Open File"
                };

                let request = match ashpd::desktop::file_chooser::OpenFileRequest::default()
                    .identifier(identifier.await)
                    .modal(true)
                    .title(title)
                    .accept_label(options.prompt.as_ref().map(gpui::SharedString::as_str))
                    .multiple(options.multiple)
                    .directory(options.directories)
                    .send()
                    .await
                {
                    Ok(request) => request,
                    Err(err) => {
                        let result = match err {
                            ashpd::Error::PortalNotFound(_) => anyhow!(FILE_PICKER_PORTAL_MISSING),
                            err => err.into(),
                        };
                        let _ = done_tx.send(Err(result));
                        return;
                    }
                };

                let result = match request.response() {
                    Ok(response) => Ok(Some(
                        response
                            .uris()
                            .iter()
                            .filter_map(file_picker_path)
                            .collect::<Vec<_>>(),
                    )),
                    Err(error) if file_picker_response_was_cancelled(&error) => Ok(None),
                    Err(e) => Err(e.into()),
                };
                let _ = done_tx.send(result);
            })
            .detach();
        done_rx
    }

    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        let (done_tx, done_rx) = oneshot::channel();

        if directory.as_os_str().as_encoded_bytes().contains(&0)
            || suggested_name.is_some_and(|name| name.contains('\0'))
        {
            let _ = done_tx.send(Err(anyhow!("Save paths cannot contain a NUL byte")));
            return done_rx;
        }

        #[cfg(not(any(feature = "wayland", feature = "x11")))]
        let _ = (done_tx.send(Ok(None)), directory, suggested_name);

        #[cfg(any(feature = "wayland", feature = "x11"))]
        let identifier = self.connection.borrow().window_identifier();

        #[cfg(any(feature = "wayland", feature = "x11"))]
        self.foreground_executor()
            .spawn({
                let directory = directory.to_owned();
                let suggested_name = suggested_name.map(|s| s.to_owned());

                async move {
                    let mut request_builder =
                        ashpd::desktop::file_chooser::SaveFileRequest::default()
                            .identifier(identifier.await)
                            .modal(true)
                            .title("Save File")
                            // The portal is another process, with its own working directory.
                            .current_folder::<PathBuf>(std::path::absolute(directory).ok())
                            .expect("pathbuf should not be nul terminated");

                    if let Some(suggested_name) = suggested_name {
                        request_builder = request_builder.current_name(suggested_name.as_str());
                    }

                    let request = match request_builder.send().await {
                        Ok(request) => request,
                        Err(err) => {
                            let result = match err {
                                ashpd::Error::PortalNotFound(_) => {
                                    anyhow!(FILE_PICKER_PORTAL_MISSING)
                                }
                                err => err.into(),
                            };
                            let _ = done_tx.send(Err(result));
                            return;
                        }
                    };

                    let result = match request.response() {
                        Ok(response) => Ok(response.uris().first().and_then(file_picker_path)),
                        Err(error) if file_picker_response_was_cancelled(&error) => Ok(None),
                        Err(e) => Err(e.into()),
                    };
                    let _ = done_tx.send(result);
                }
            })
            .detach();

        done_rx
    }

    fn reveal_path(&self, path: &Path) {
        self.connection.borrow().reveal_path(path_for_reveal(path));
    }

    fn open_with_system(&self, path: &Path) {
        let path = path.to_owned();
        let environment = self.connection.borrow().graphical_environment();
        let activation_token = self.connection.borrow().request_activation_token();
        self.foreground_executor()
            .background_executor()
            .spawn(async move {
                let activation_token = match activation_token {
                    Some(mut token) => token.next().await,
                    None => None,
                };
                #[cfg(any(feature = "wayland", feature = "x11"))]
                if !has_program("xdg-open") {
                    let environment = environment.unwrap_or_else(GraphicalEnvironment::detect);
                    let token = activation_token.as_deref();
                    run_open_commands(path.as_os_str(), token, &environment, LAUNCHER_FAILS_WITHIN)
                        .await;
                    return;
                }
                let mut command = new_std_command("xdg-open");
                command.arg(path);
                if let Some(token) = activation_token {
                    command.env("XDG_ACTIVATION_TOKEN", token);
                }
                if let Some(environment) = environment {
                    environment.apply_to(&mut command);
                }
                // Without a desktop environment, `xdg-open` only exits when the program does.
                async_process::Command::from(command)
                    .status()
                    .await
                    .context("invoking xdg-open")
                    .log_err();
            })
            .detach();
    }

    fn callbacks(&self) -> Rc<PlatformCallbacks> {
        self.with_common(|common| common.callbacks.clone())
    }

    fn on_system_sleep(&self, callback: Box<dyn FnMut()>) {
        self.with_common(|common| {
            common.callbacks.system_sleep.set(callback);
            common.start_power_listener();
        });
    }

    fn on_system_wake(&self, callback: Box<dyn FnMut()>) {
        self.with_common(|common| {
            common.callbacks.system_wake.set(callback);
            common.start_power_listener();
        });
    }

    fn set_app_identity(&self, identifier: &str, name: &str) {
        self.with_common(|common| {
            common.app_identity = Some(AppIdentity {
                identifier: identifier.to_string(),
                name: name.to_string(),
            });
        });
    }

    fn show_system_notification(&self, notification: gpui::SystemNotification) {
        self.with_common(|common| {
            common.system_notifications.show(
                &common.foreground_executor.background_executor(),
                common.app_identity.as_ref(),
                notification,
            )
        });
    }

    fn dismiss_system_notification(&self, tag: &str) -> Task<()> {
        self.with_common(|common| {
            common
                .system_notifications
                .dismiss(&common.foreground_executor.background_executor(), tag)
        })
    }

    fn on_system_notification_response(
        &self,
        callback: Box<dyn FnMut(gpui::SystemNotificationResponse)>,
    ) {
        self.with_common(|common| {
            let executor = common.foreground_executor.clone();
            common.system_notifications.on_response(&executor, callback)
        });
    }

    fn app_path(&self) -> Result<PathBuf> {
        // get the path of the executable of the current process
        Ok(strip_deleted_suffix(env::current_exe()?, Path::exists))
    }

    fn set_cursor_style(&self, style: CursorStyle) {
        self.connection.borrow().set_cursor_style(style)
    }

    fn hide_cursor_until_mouse_moves(&self) {
        self.connection.borrow().hide_cursor_until_mouse_moves()
    }

    fn is_cursor_visible(&self) -> bool {
        self.connection.borrow().is_cursor_visible()
    }

    fn should_auto_hide_scrollbars(&self) -> bool {
        self.with_common(|common| common.auto_hide_scrollbars)
    }

    fn write_credentials(&self, key: &str, username: &str, password: &[u8]) -> Task<Result<()>> {
        let key = key.to_string();
        let username = username.to_string();
        let password = password.to_vec();
        let executor = self.foreground_executor().background_executor();
        executor.spawn(async move {
            let keyring = oo7::Keyring::new().await?;
            keyring.unlock().await?;
            write_keyring_credentials(&keyring, &key, &username, password).await
        })
    }

    fn read_credentials(&self, key: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        let key = key.to_string();
        let executor = self.foreground_executor().background_executor();
        executor.spawn(async move {
            let keyring = oo7::Keyring::new().await?;
            keyring.unlock().await?;

            let items = keyring
                .search_items(&[(CREDENTIAL_KEY_ATTRIBUTE, &key)])
                .await?;
            let Some(item) = items.first() else {
                return Ok(None);
            };
            let attributes = item.attributes().await?;
            let username = attributes
                .get("username")
                .context("Cannot find username in stored credentials")?;
            item.unlock().await?;
            let secret = item.secret().await?;
            Ok(Some((username.to_string(), secret.to_vec())))
        })
    }

    fn delete_credentials(&self, key: &str) -> Task<Result<()>> {
        let key = key.to_string();
        let executor = self.foreground_executor().background_executor();
        executor.spawn(async move {
            let keyring = oo7::Keyring::new().await?;
            keyring.unlock().await?;
            delete_keyring_credentials(&keyring, &key).await
        })
    }

    fn window_appearance(&self) -> WindowAppearance {
        self.with_common(|common| common.window_appearance())
    }

    fn set_window_appearance(&self, appearance: Option<WindowAppearance>) {
        self.with_common(|common| common.appearance_override = appearance);
        self.connection.borrow().apply_appearance();
    }

    fn button_layout(&self) -> Option<WindowButtonLayout> {
        Some(self.with_common(|common| common.button_layout))
    }

    fn text_scale_factor(&self) -> f32 {
        self.with_common(|common| common.text_scale_factor)
    }

    fn register_url_scheme(&self, scheme: &str) -> Task<anyhow::Result<()>> {
        let scheme = scheme.to_owned();
        let app_identity = self.with_common(|common| common.app_identity.clone());
        let executable = match self.app_path() {
            Ok(path) => restart_program(path, env::var_os("APPIMAGE"), env::var_os("APPDIR")),
            Err(error) => return Task::ready(Err(error)),
        };
        let executor = self.foreground_executor().background_executor();
        executor
            .spawn(async move { url_scheme::register(&scheme, app_identity.as_ref(), &executable) })
    }

    fn write_clipboard(&self, kind: ClipboardKind, item: ClipboardItem) {
        self.connection.borrow().write_clipboard(kind, item)
    }

    fn set_clipboard_image_preferences(&self, preferences: ClipboardImagePreferences) {
        self.clipboard_image_preferences.replace(preferences);
        #[cfg(feature = "wayland")]
        if let DisplayConnection::Wayland(connection) = &*self.connection.borrow() {
            connection.invalidate_clipboard_reads();
        }
    }

    fn read_clipboard(&self, kind: ClipboardKind) -> Option<ClipboardItem> {
        self.connection
            .borrow()
            .read_clipboard(kind, &self.clipboard_image_preferences.borrow())
            .map(normalize_clipboard_text)
    }

    fn add_recent_document(&self, path: &Path) {
        let path = path.to_owned();
        let (executor, app_name) = self.with_common(|common| {
            (
                common.foreground_executor.background_executor(),
                common
                    .app_identity
                    .as_ref()
                    .map(|identity| identity.name.clone()),
            )
        });
        let app_path = self.app_path().ok();
        executor
            .spawn_blocking(move || {
                crate::linux::recent_documents::record(
                    &path,
                    app_name.as_deref(),
                    app_path.as_deref(),
                )
                .log_err();
            })
            .detach();
    }
}

async fn write_keyring_credentials(
    keyring: &oo7::Keyring,
    key: &str,
    username: &str,
    password: Vec<u8>,
) -> Result<()> {
    keyring
        .create_item(
            key,
            &[(CREDENTIAL_KEY_ATTRIBUTE, key), ("username", username)],
            password,
            true,
        )
        .await?;
    // `create_item` only replaces an item that has the same username.
    for item in keyring
        .search_items(&[(CREDENTIAL_KEY_ATTRIBUTE, key)])
        .await?
    {
        if item.attributes().await?.get("username").map(String::as_str) != Some(username) {
            item.delete().await?;
        }
    }
    Ok(())
}

async fn delete_keyring_credentials(keyring: &oo7::Keyring, key: &str) -> Result<()> {
    keyring.delete(&[(CREDENTIAL_KEY_ATTRIBUTE, key)]).await?;
    Ok(())
}

/// The program to start again in place of `executable`. An AppImage runs its program from a
/// temporary mount of the image, which an update doesn't change, so the image itself is started.
/// `image` and `folder` are the `APPIMAGE` and `APPDIR` of its environment, which other programs
/// inherit too.
fn restart_program(
    executable: PathBuf,
    image: Option<std::ffi::OsString>,
    folder: Option<std::ffi::OsString>,
) -> PathBuf {
    let runs_from = |folder: std::ffi::OsString| {
        let folder = std::fs::canonicalize(&folder).unwrap_or_else(|_| PathBuf::from(folder));
        !folder.as_os_str().is_empty() && executable.starts_with(folder)
    };
    match image {
        Some(image) if !image.is_empty() && folder.is_some_and(runs_from) => image.into(),
        _ => executable,
    }
}

/// Linux appends ` (deleted)` to the path of the running executable once it has been removed, for
/// example by an update that replaced it.
fn strip_deleted_suffix(path: PathBuf, exists: impl Fn(&Path) -> bool) -> PathBuf {
    match path.as_os_str().as_bytes().strip_suffix(b" (deleted)") {
        Some(original) if !exists(&path) => PathBuf::from(OsStr::from_bytes(original)),
        Some(_) | None => path,
    }
}

/// A launcher that runs for longer than this has opened its target. Without a desktop environment,
/// `xdg-open` waits until the browser that it started ends, and fails if the browser crashed. This is
/// longer than the 25 seconds that a launcher can wait for a D-Bus answer.
#[cfg(any(feature = "wayland", feature = "x11"))]
const LAUNCHER_FAILS_WITHIN: Duration = Duration::from_secs(30);

/// Opens `target` with the first of the desktop's launchers that succeeds. Returns whether one
/// did. One that fails later than `fails_within` counts as successful.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) async fn run_open_commands(
    target: &std::ffi::OsStr,
    activation_token: Option<&str>,
    environment: &GraphicalEnvironment,
    fails_within: Duration,
) -> bool {
    for mut command in open::commands(target) {
        environment.apply_to(&mut command);
        if let Some(token) = activation_token {
            command.env("XDG_ACTIVATION_TOKEN", token);
        }
        let program = format!("{:?}", command.get_program());
        let started_at = std::time::Instant::now();
        match async_process::Command::from(command).spawn() {
            Ok(mut child) => match child.status().await {
                Ok(status) if status.success() => return true,
                Ok(status) => {
                    log::error!("Command {} exited with status: {}", program, status);
                    if started_at.elapsed() >= fails_within {
                        return true;
                    }
                }
                Err(error) => log::error!("Failed to get status from {}: {}", program, error),
            },
            Err(error) => log::error!("Failed to open with {}: {}", program, error),
        }
    }
    false
}

#[cfg(any(feature = "wayland", feature = "x11"))]
fn has_program(name: &str) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    let search_path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&search_path).any(|directory| {
        std::fs::metadata(directory.join(name))
            .is_ok_and(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
    })
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn open_uri_internal(
    executor: BackgroundExecutor,
    uri: &str,
    activation_token: Option<String>,
    environment: GraphicalEnvironment,
) {
    if let Some(uri) = ashpd::Uri::parse(uri).log_err() {
        executor
            .spawn(async move {
                let opened = run_open_commands(
                    uri.as_str().as_ref(),
                    activation_token.as_deref(),
                    &environment,
                    LAUNCHER_FAILS_WITHIN,
                )
                .await;
                if !opened {
                    match ashpd::desktop::open_uri::OpenFileRequest::default()
                        .activation_token(activation_token.map(ashpd::ActivationToken::from))
                        .send_uri(&uri)
                        .await
                        .and_then(|e| e.response())
                    {
                        Ok(()) => {}
                        Err(ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)) => {}
                        Err(e) => {
                            log::error!("Failed to open with dbus: {}", e);
                        }
                    }
                }
            })
            .detach();
    }
}

fn path_for_reveal(path: &Path) -> PathBuf {
    // The launcher needs a nonempty directory if the portal cannot reveal the file.
    if path.parent() == Some(Path::new("")) {
        Path::new(".").join(path)
    } else {
        path.to_owned()
    }
}

#[test]
fn revealing_a_bare_filename_has_a_nonempty_parent() {
    let path = path_for_reveal(Path::new("download.pdf"));
    assert_eq!(path.parent(), Some(Path::new(".")));
    assert_eq!(path.file_name(), Some(std::ffi::OsStr::new("download.pdf")));
    for file in ["dir/file", "/dir/file"] {
        assert_eq!(path_for_reveal(Path::new(file)), Path::new(file));
    }
}

#[cfg(any(feature = "x11", feature = "wayland"))]
pub(super) fn reveal_path_internal(
    executor: BackgroundExecutor,
    path: PathBuf,
    activation_token: Option<String>,
    environment: GraphicalEnvironment,
) {
    executor
        .spawn(async move {
            // The portal takes files and folders that the user may read. Opening a named pipe for it
            // would wait for a writer.
            let is_file_or_folder = std::fs::metadata(&path)
                .is_ok_and(|metadata| metadata.is_file() || metadata.is_dir());
            if !is_file_or_folder || File::open(&path).is_err() {
                let folder = path
                    .parent()
                    .filter(|folder| !folder.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                run_open_commands(
                    folder.as_os_str(),
                    activation_token.as_deref(),
                    &environment,
                    LAUNCHER_FAILS_WITHIN,
                )
                .await;
                return;
            }
            if let Some(dir) = File::open(path.clone()).log_err() {
                match ashpd::desktop::open_uri::OpenDirectoryRequest::default()
                    .activation_token(activation_token.clone().map(ashpd::ActivationToken::from))
                    .send(&dir.as_fd())
                    .await
                    .and_then(|request| request.response())
                {
                    Ok(())
                    | Err(ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)) => {
                        return;
                    }
                    Err(e) => log::error!("Failed to open with dbus: {}", e),
                }
            }
            let directory = if path.is_dir() {
                path.as_path()
            } else {
                path.parent().unwrap_or(Path::new(""))
            };
            run_open_commands(
                directory.as_os_str(),
                activation_token.as_deref(),
                &environment,
                LAUNCHER_FAILS_WITHIN,
            )
            .await;
        })
        .detach();
}

#[cfg(any(feature = "wayland", feature = "x11"))]
#[derive(Default)]
pub(super) struct ClickState {
    pub(super) clicks: ClickCounter<MousePress>,
    /// How long a second press can follow the first and how far from it, where the desktop says.
    interval: Option<Duration>,
    distance: Option<Pixels>,
}

#[cfg(any(feature = "wayland", feature = "x11"))]
#[derive(Default)]
pub(super) struct MousePress {
    window: WindowId,
    position: Point<Pixels>,
    time: u32,
}

#[cfg(any(feature = "wayland", feature = "x11"))]
impl ClickState {
    pub(super) fn set_limits(&mut self, interval: Option<Duration>, distance: Option<Pixels>) {
        self.interval = interval;
        self.distance = distance;
    }

    /// `time` is when the display server saw the press, in milliseconds that wrap around. A slow
    /// frame can delay the event itself.
    pub(super) fn press(
        &mut self,
        window: WindowId,
        button: MouseButton,
        position: Point<Pixels>,
        time: u32,
    ) -> usize {
        let interval = self.interval.unwrap_or(DOUBLE_CLICK_INTERVAL);
        let distance = self.distance.unwrap_or(DOUBLE_CLICK_DISTANCE);
        let press = MousePress {
            window,
            position,
            time,
        };
        self.clicks.press(button, press, |last| {
            let elapsed = Duration::from_millis(time.wrapping_sub(last.time).into());
            last.window == window
                && elapsed < interval
                && is_within_distance(last.position, position, distance)
        })
    }
}

/// The mouse buttons that went down in a window.
///
/// A dialog can open before they are up again. The window needs the release then, as with a finger:
/// it ends a selection or the drag of a scrollbar, which would go on once the dialog has closed.
#[cfg(any(feature = "wayland", feature = "x11"))]
#[derive(Default)]
pub(super) struct PressedButtons(HeldButtons);

#[cfg(any(feature = "wayland", feature = "x11"))]
impl PressedButtons {
    /// Follows an input that the window gets unless a dialog blocks it. Returns whether it is the
    /// release of a button that went down in the window.
    pub(super) fn follow(&mut self, input: &PlatformInput, is_blocked: bool) -> bool {
        match input {
            PlatformInput::MouseDown(event) if !is_blocked => {
                self.0.press(event.button);
                false
            }
            PlatformInput::MouseUp(event) => self.0.release(event.button),
            // The release of a button that drags files out of the window doesn't reach it.
            PlatformInput::FileDrop(FileDropEvent::Ended) => {
                self.0.release(MouseButton::Left);
                false
            }
            _ => false,
        }
    }
}

/// Whether a window gets this input while a dialog blocks it. The pointer and the keyboard can still
/// leave the window, which ends its hover and releases its modifiers.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn reaches_blocked_window(input: &PlatformInput, is_active: bool) -> bool {
    match input {
        PlatformInput::MouseExited(_) => true,
        // A finger that landed before the dialog opened still has to lift.
        PlatformInput::Touch(event) => {
            matches!(event.phase, TouchPhase::Ended | TouchPhase::Cancelled)
        }
        // While the window has the keyboard, the release of a modifier can run a key binding.
        PlatformInput::ModifiersChanged(event) => {
            !is_active && event.modifiers == Modifiers::default()
        }
        _ => false,
    }
}

#[cfg(all(test, any(feature = "wayland", feature = "x11")))]
pub(super) fn is_within_click_distance(a: Point<Pixels>, b: Point<Pixels>) -> bool {
    is_within_distance(a, b, DOUBLE_CLICK_DISTANCE)
}

#[cfg(any(feature = "wayland", feature = "x11"))]
fn is_within_distance(a: Point<Pixels>, b: Point<Pixels>, distance: Pixels) -> bool {
    let diff = a - b;
    diff.x.abs() <= distance && diff.y.abs() <= distance
}

/// Creates an XKB context for keymaps supplied by Wayland or X11.
///
/// Server keymaps are already resolved and need no local keyboard definitions.
/// Loading default include paths can fail on systems without those files.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn new_xkb_context() -> anyhow::Result<xkb::Context> {
    validate_xkb_context(xkb::Context::new(xkb::CONTEXT_NO_DEFAULT_INCLUDES))
}

#[cfg(any(feature = "wayland", feature = "x11"))]
fn validate_xkb_context(context: xkb::Context) -> anyhow::Result<xkb::Context> {
    ensure!(
        !context.get_raw_ptr().is_null(),
        "libxkbcommon failed to create an XKB context"
    );
    Ok(context)
}

/// What loads the compose sequences of the user's locale.
///
/// The table is a text file of thousands of lines, so it is only read for the first key press that
/// can be part of a sequence, and not before the first window.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) struct ComposeLoader {
    context: xkb::Context,
    locales: Vec<OsString>,
}

#[cfg(any(feature = "wayland", feature = "x11"))]
impl ComposeLoader {
    pub(super) fn new(context: &xkb::Context) -> Self {
        Self::from_env(context, |name| env::var_os(name))
    }

    fn from_env(context: &xkb::Context, var: impl Fn(&str) -> Option<OsString>) -> Self {
        // POSIX precedence for the character type locale. An empty variable counts as unset.
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"]
            .into_iter()
            .filter_map(var)
            .find(|locale| !locale.is_empty());
        Self {
            context: context.clone(),
            locales: locale.into_iter().chain([OsString::from("C")]).collect(),
        }
    }

    fn load(self) -> Option<xkb::compose::State> {
        self.locales.iter().find_map(|locale| {
            let table = xkb::compose::Table::new_from_locale(
                &self.context,
                locale,
                xkb::compose::COMPILE_NO_FLAGS,
            )
            .ok()?;
            Some(xkb::compose::State::new(
                &table,
                xkb::compose::STATE_NO_FLAGS,
            ))
        })
    }
}

/// Takes the compose state for a key press, and loads it if this is the first one.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn take_compose_state(
    state: &mut Option<xkb::compose::State>,
    loader: &mut Option<ComposeLoader>,
) -> Option<xkb::compose::State> {
    let loader = loader.take();
    state.take().or_else(|| loader?.load())
}

#[cfg(any(feature = "x11", feature = "wayland"))]
pub(super) fn is_utf8_plain_text(mime_type: &str) -> bool {
    const OWS: [char; 2] = [' ', '\t'];

    let Some((media_type, mut rest)) = mime_type.split_once(';') else {
        return false;
    };
    if !media_type
        .trim_matches(OWS)
        .eq_ignore_ascii_case("text/plain")
    {
        return false;
    }

    let mut has_utf8_charset = false;
    loop {
        rest = rest.trim_start_matches(OWS);
        if rest.is_empty() {
            return has_utf8_charset;
        }
        if let Some(after_semicolon) = rest.strip_prefix(';') {
            rest = after_semicolon;
            continue;
        }

        let Some(eq_index) = rest.find(['=', ';']) else {
            return false;
        };
        if rest.as_bytes()[eq_index] != b'=' {
            return false;
        }
        let name = rest[..eq_index].trim_end_matches(OWS);
        if !is_mime_token(name) {
            return false;
        }
        rest = rest[eq_index + 1..].trim_start_matches(OWS);

        let is_charset = name.eq_ignore_ascii_case("charset");
        let is_utf8_value = if let Some(after_quote) = rest.strip_prefix('"') {
            let Some((raw_value, after_closing_quote)) = parse_quoted_string(after_quote) else {
                return false;
            };
            rest = after_closing_quote.trim_start_matches(OWS);
            if !rest.is_empty() {
                let Some(after_semicolon) = rest.strip_prefix(';') else {
                    return false;
                };
                rest = after_semicolon;
            }
            is_charset && quoted_value_eq_ignore_ascii_case(raw_value, "utf-8")
        } else {
            let (raw_value, next_rest) = rest.split_once(';').unwrap_or((rest, ""));
            rest = next_rest;
            let value = raw_value.trim_end_matches(OWS);
            if !is_mime_token(value) {
                return false;
            }
            is_charset && value.eq_ignore_ascii_case("utf-8")
        };

        if is_charset {
            if has_utf8_charset || !is_utf8_value {
                return false;
            }
            has_utf8_charset = true;
        }
    }
}

#[cfg(any(feature = "x11", feature = "wayland"))]
fn is_mime_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && !b"()<>@,;:\\\"/[]?=".contains(&byte))
}

#[cfg(any(feature = "x11", feature = "wayland"))]
fn parse_quoted_string(input: &str) -> Option<(&str, &str)> {
    let mut escaped = false;
    for (index, ch) in input.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some((&input[..index], &input[index + 1..]));
        }
    }
    None
}

#[cfg(any(feature = "x11", feature = "wayland"))]
fn quoted_value_eq_ignore_ascii_case(raw_value: &str, expected: &str) -> bool {
    let mut expected_bytes = expected.bytes();
    let mut escaped = false;
    for ch in raw_value.chars() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
            continue;
        }
        let Some(expected_byte) = expected_bytes.next() else {
            return false;
        };
        if !ch.is_ascii() || !(ch as u8).eq_ignore_ascii_case(&expected_byte) {
            return false;
        }
    }
    !escaped && expected_bytes.next().is_none()
}

/// Removes the byte order mark and Windows line endings from plain text without metadata.
/// Metadata refers to the text as it is, so text with metadata keeps it.
fn normalize_clipboard_text(mut item: ClipboardItem) -> ClipboardItem {
    for entry in &mut item.entries {
        if let gpui::ClipboardEntry::String(text) = entry
            && text.metadata.is_none()
        {
            text.text = gpui::normalize_clipboard_text(std::mem::take(&mut text.text));
        }
    }
    item
}

/// The mime types that other programs read copied files from, and the item's files in each.
/// All files or none: a path that can't be resolved, such as an empty one, isn't just left out.
#[cfg(any(feature = "x11", feature = "wayland"))]
pub(super) fn clipboard_files(item: &ClipboardItem) -> Option<[(&'static str, String); 2]> {
    let paths = item.entries().iter().flat_map(|entry| match entry {
        gpui::ClipboardEntry::ExternalPaths(paths) => paths.paths(),
        gpui::ClipboardEntry::String(_) | gpui::ClipboardEntry::Image(_) => &[],
    });
    let uris = paths
        .map(|path| url::Url::from_file_path(std::path::absolute(path).ok()?).ok())
        .collect::<Option<Vec<_>>>()
        .filter(|uris| !uris.is_empty())?;
    let mut uri_list = String::new();
    let mut copied_files = "copy".to_owned();
    for uri in &uris {
        uri_list.extend([uri.as_str(), "\r\n"]);
        copied_files.extend(["\n", uri.as_str()]);
    }
    Some([
        ("text/uri-list", uri_list),
        // Thunar, for example, only reads this one.
        ("x-special/gnome-copied-files", copied_files),
    ])
}

#[cfg(feature = "wayland")]
pub(super) const PIPE_READ_TIMEOUT: Duration = Duration::from_secs(4);

/// How long a whole transfer from another application can take, however steadily the data arrives.
#[cfg(any(feature = "x11", feature = "wayland"))]
pub(super) const TRANSFER_TIME: Duration = Duration::from_secs(30);

/// The most bytes that a pasted item can have. Pictures can be far larger than lists of paths.
#[cfg(any(feature = "x11", feature = "wayland"))]
pub(super) const CLIPBOARD_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Reads a pasted item. See [`read_fd_with_limit`] for what ends it.
#[cfg(feature = "wayland")]
pub(super) fn read_fd_with_timeout(
    fd: filedescriptor::FileDescriptor,
    timeout: Duration,
) -> Result<Vec<u8>> {
    let deadline = std::time::Instant::now() + TRANSFER_TIME;
    read_fd_with_limit(fd, timeout, CLIPBOARD_MAX_BYTES, deadline)
}

/// Reads a pipe into memory. See [`copy_fd`] for what ends it.
#[cfg(feature = "wayland")]
pub(super) fn read_fd_with_limit(
    fd: filedescriptor::FileDescriptor,
    timeout: Duration,
    limit: usize,
    deadline: std::time::Instant,
) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    copy_fd(fd, &mut buffer, timeout, limit as u64, deadline)?;
    Ok(buffer)
}

/// Reads a pipe that another program writes until that program closes it. Fails after a pause of
/// `timeout`, once there are more than `limit` bytes, or at `deadline`, however steadily the bytes
/// arrive.
#[cfg(feature = "wayland")]
pub(super) fn copy_fd(
    mut fd: filedescriptor::FileDescriptor,
    target: &mut impl std::io::Write,
    timeout: Duration,
    limit: u64,
    deadline: std::time::Instant,
) -> Result<()> {
    fd.set_non_blocking(true)?;
    let mut left_bytes = limit;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            anyhow::bail!("the source took too long to write all data to the pipe");
        }
        let timeout = left.min(timeout);
        let mut poll_fds = [filedescriptor::pollfd {
            fd: fd.as_raw_fd(),
            events: filedescriptor::POLLIN,
            revents: 0,
        }];
        let ready = match filedescriptor::poll(&mut poll_fds, Some(timeout)) {
            Ok(ready) => ready,
            Err(filedescriptor::Error::Poll(err))
                if err.kind() == std::io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        if ready == 0 {
            anyhow::bail!("timed out waiting for data on pipe after {timeout:?}");
        }
        match fd.read(&mut chunk) {
            Ok(0) => return Ok(()),
            Ok(len) if len as u64 > left_bytes => {
                anyhow::bail!("got more than {limit} bytes on pipe")
            }
            Ok(len) => {
                target.write_all(&chunk[..len])?;
                left_bytes -= len as u64;
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
}

/// The `text/uri-list` of files that are dragged out of a window.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn file_uri_list(paths: &gpui::FileDragPaths) -> String {
    paths
        .entries()
        .iter()
        .filter_map(|(path, _)| Url::from_file_path(path).ok())
        .fold(String::new(), |mut list, url| {
            list.push_str(url.as_str());
            list.push_str("\r\n");
            list
        })
}

/// What a drag out of a window offers, by MIME type. It is empty if there is nothing to drag.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn external_drag_offer(payload: &gpui::ExternalDragPayload) -> DragOffer {
    match payload {
        gpui::ExternalDragPayload::Files(paths) => {
            let uri_list = file_uri_list(paths);
            (!uri_list.is_empty())
                .then(|| ("text/uri-list".to_owned(), uri_list.into_bytes().into()))
                .into_iter()
                .collect()
        }
        gpui::ExternalDragPayload::Text(text) if text.text().is_empty() => DragOffer::default(),
        gpui::ExternalDragPayload::Text(text) => {
            let plain: Arc<[u8]> = text.text().as_bytes().into();
            let names = ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
            let plain = names.map(|name| (name.to_owned(), plain.clone()));
            text.formats().iter().cloned().chain(plain).collect()
        }
    }
}

/// The formats of a drag out of a window, the ones to prefer first.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) type DragOffer = Arc<[(String, Arc<[u8]>)]>;

/// The paths of the local files that a `text/uri-list` names.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn paths_from_uri_list(uri_list: &str) -> SmallVec<[PathBuf; 2]> {
    crate::linux::copied_files::parse_uri_list(uri_list)
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) const DEFAULT_CURSOR_ICON_NAME: &str = "left_ptr";

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn cursor_style_to_icon_names(style: CursorStyle) -> &'static [&'static str] {
    // Based on cursor names from chromium:
    // https://github.com/chromium/chromium/blob/d3069cf9c973dc3627fa75f64085c6a86c8f41bf/ui/base/cursor/cursor_factory.cc#L113
    match style {
        CursorStyle::Arrow => &[DEFAULT_CURSOR_ICON_NAME],
        CursorStyle::IBeam => &["text", "xterm"],
        CursorStyle::Crosshair => &["crosshair", "cross"],
        CursorStyle::ClosedHand => &["closedhand", "grabbing", "hand2"],
        CursorStyle::OpenHand => &["openhand", "grab", "hand1"],
        CursorStyle::PointingHand => &["pointer", "hand", "hand2"],
        CursorStyle::ResizeLeft => &["w-resize", "left_side"],
        CursorStyle::ResizeRight => &["e-resize", "right_side"],
        CursorStyle::ResizeLeftRight => &["ew-resize", "sb_h_double_arrow"],
        CursorStyle::ResizeUp => &["n-resize", "top_side"],
        CursorStyle::ResizeDown => &["s-resize", "bottom_side"],
        CursorStyle::ResizeUpDown => &["sb_v_double_arrow", "ns-resize"],
        CursorStyle::ResizeUpLeftDownRight => &["size_fdiag", "bd_double_arrow", "nwse-resize"],
        CursorStyle::ResizeUpRightDownLeft => &["size_bdiag", "nesw-resize", "fd_double_arrow"],
        CursorStyle::ResizeColumn => &["col-resize", "sb_h_double_arrow"],
        CursorStyle::ResizeRow => &["row-resize", "sb_v_double_arrow"],
        CursorStyle::IBeamCursorForVerticalLayout => &["vertical-text"],
        CursorStyle::OperationNotAllowed => &["not-allowed", "crossed_circle"],
        CursorStyle::DragLink => &["alias"],
        CursorStyle::DragCopy => &["copy"],
        CursorStyle::ContextualMenu => &["context-menu"],
    }
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn log_cursor_icon_warning(message: impl std::fmt::Display) {
    if let Ok(xcursor_path) = env::var("XCURSOR_PATH") {
        log::warn!(
            "{:#}\ncursor icon loading may be failing if XCURSOR_PATH environment variable is invalid. \
                    XCURSOR_PATH overrides the default icon search. Its current value is '{}'",
            message,
            xcursor_path
        );
    } else {
        log::warn!("{:#}", message);
    }
}

#[cfg(any(feature = "wayland", feature = "x11"))]
fn guess_ascii(keycode: Keycode, shift: bool) -> Option<char> {
    let c = match (keycode.raw(), shift) {
        (10, false) => '1',
        (10, true) => '!',
        (11, false) => '2',
        (11, true) => '@',
        (12, false) => '3',
        (12, true) => '#',
        (13, false) => '4',
        (13, true) => '$',
        (14, false) => '5',
        (14, true) => '%',
        (15, false) => '6',
        (15, true) => '^',
        (16, false) => '7',
        (16, true) => '&',
        (17, false) => '8',
        (17, true) => '*',
        (18, false) => '9',
        (18, true) => '(',
        (19, false) => '0',
        (19, true) => ')',
        (24, _) => 'q',
        (25, _) => 'w',
        (26, _) => 'e',
        (27, _) => 'r',
        (28, _) => 't',
        (29, _) => 'y',
        (30, _) => 'u',
        (31, _) => 'i',
        (32, _) => 'o',
        (33, _) => 'p',
        (34, false) => '[',
        (34, true) => '{',
        (35, false) => ']',
        (35, true) => '}',
        (38, _) => 'a',
        (39, _) => 's',
        (40, _) => 'd',
        (41, _) => 'f',
        (42, _) => 'g',
        (43, _) => 'h',
        (44, _) => 'j',
        (45, _) => 'k',
        (46, _) => 'l',
        (47, false) => ';',
        (47, true) => ':',
        (48, false) => '\'',
        (48, true) => '"',
        (49, false) => '`',
        (49, true) => '~',
        (51, false) => '\\',
        (51, true) => '|',
        (52, _) => 'z',
        (53, _) => 'x',
        (54, _) => 'c',
        (55, _) => 'v',
        (56, _) => 'b',
        (57, _) => 'n',
        (58, _) => 'm',
        (59, false) => ',',
        (59, true) => '<',
        (60, false) => '.',
        (60, true) => '>',
        (61, false) => '/',
        (61, true) => '?',

        _ => return None,
    };

    Some(c)
}

/// Returns the symbol whose control code libxkbcommon reports for Ctrl and a key that has no ASCII
/// symbol in the active layout. The code alone is ambiguous: `[` and `{` share one.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn ascii_symbol_from_layouts(state: &State, keycode: Keycode) -> Option<char> {
    let keymap = state.get_keymap();
    (0..keymap.num_layouts_for_key(keycode))
        .find_map(|layout| {
            let level = state.key_get_level(keycode, layout);
            match keymap.key_get_syms_by_level(keycode, layout, level) {
                [keysym] => u8::try_from(keysym.raw()).ok().filter(u8::is_ascii),
                _ => None,
            }
        })
        .filter(u8::is_ascii_graphic)
        .map(char::from)
}

/// Returns the Latin letter or the digit of a key that types a symbol in a layout without Latin
/// letters, such as `w` for the `'` key of a Hebrew keyboard or `2` for the `/` key of a Thai one.
/// Windows names these keys the same way.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn latin_name_of_symbol_key(state: &State, keycode: Keycode) -> Option<char> {
    let keymap = state.get_keymap();
    let typed = |keycode, layout, level| match keymap.key_get_syms_by_level(keycode, layout, level)
    {
        [keysym] => keysym.key_char(),
        _ => None,
    };
    let has_letters = |layout| {
        (24..=33).chain(38..=46).chain(52..=58).any(|keycode| {
            typed(Keycode::new(keycode), layout, 0)
                .is_some_and(|character| character.is_ascii_alphabetic())
        })
    };
    let layout = state.key_get_layout(keycode);
    // A key without symbols has no layout. libxkbcommon can read out of bounds if it is asked
    // for the symbols of that one.
    if layout == xkb::LAYOUT_INVALID || has_letters(layout) {
        return None;
    }
    let name = match (0..keymap.num_layouts()).find(|layout| has_letters(*layout)) {
        Some(layout) => typed(keycode, layout, 0),
        None => guess_ascii(keycode, false),
    }?;
    // Some keyboards type the digit with Shift, so that its shortcut needs Shift too.
    let is_digit = || {
        let layout = state.key_get_layout(keycode);
        name.is_ascii_digit()
            && state.key_get_level(keycode, layout) == 0
            && !typed(keycode, layout, 1).is_some_and(|character| character.is_ascii_digit())
    };
    (name.is_ascii_alphabetic() || is_digit()).then_some(name)
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn keystroke_from_xkb(
    state: &State,
    mut modifiers: gpui::Modifiers,
    keycode: Keycode,
) -> gpui::Keystroke {
    let key_utf32 = state.key_get_utf32(keycode);
    let key_utf8 = state.key_get_utf8(keycode);
    let key_sym = state.key_get_one_sym(keycode);

    let key = match key_sym {
        Keysym::Return => "enter".to_owned(),
        Keysym::Prior => "pageup".to_owned(),
        Keysym::Next => "pagedown".to_owned(),
        Keysym::ISO_Left_Tab => "tab".to_owned(),
        Keysym::KP_Prior => "pageup".to_owned(),
        Keysym::KP_Next => "pagedown".to_owned(),
        Keysym::KP_Add => "+".to_owned(),
        Keysym::KP_Subtract => "-".to_owned(),
        Keysym::KP_Multiply => "*".to_owned(),
        Keysym::KP_Divide => "/".to_owned(),
        Keysym::KP_Decimal => ".".to_owned(),
        Keysym::KP_Separator => ",".to_owned(),
        Keysym::KP_Equal => "=".to_owned(),
        Keysym::XF86_Back => "back".to_owned(),
        Keysym::XF86_Forward => "forward".to_owned(),
        Keysym::XF86_Cut => "cut".to_owned(),
        Keysym::XF86_Copy => "copy".to_owned(),
        Keysym::XF86_Paste => "paste".to_owned(),
        Keysym::XF86_New => "new".to_owned(),
        Keysym::XF86_Open => "open".to_owned(),
        Keysym::XF86_Save => "save".to_owned(),

        Keysym::comma => ",".to_owned(),
        Keysym::period => ".".to_owned(),
        Keysym::less => "<".to_owned(),
        Keysym::greater => ">".to_owned(),
        Keysym::slash => "/".to_owned(),
        Keysym::question => "?".to_owned(),

        Keysym::semicolon => ";".to_owned(),
        Keysym::colon => ":".to_owned(),
        Keysym::apostrophe => "'".to_owned(),
        Keysym::quotedbl => "\"".to_owned(),

        Keysym::bracketleft => "[".to_owned(),
        Keysym::braceleft => "{".to_owned(),
        Keysym::bracketright => "]".to_owned(),
        Keysym::braceright => "}".to_owned(),
        Keysym::backslash => "\\".to_owned(),
        Keysym::bar => "|".to_owned(),

        Keysym::grave => "`".to_owned(),
        Keysym::asciitilde => "~".to_owned(),
        Keysym::exclam => "!".to_owned(),
        Keysym::at => "@".to_owned(),
        Keysym::numbersign => "#".to_owned(),
        Keysym::dollar => "$".to_owned(),
        Keysym::percent => "%".to_owned(),
        Keysym::asciicircum => "^".to_owned(),
        Keysym::ampersand => "&".to_owned(),
        Keysym::asterisk => "*".to_owned(),
        Keysym::parenleft => "(".to_owned(),
        Keysym::parenright => ")".to_owned(),
        Keysym::minus => "-".to_owned(),
        Keysym::underscore => "_".to_owned(),
        Keysym::equal => "=".to_owned(),
        Keysym::plus => "+".to_owned(),
        Keysym::space => "space".to_owned(),
        Keysym::BackSpace => "backspace".to_owned(),
        Keysym::Tab => "tab".to_owned(),
        Keysym::Delete => "delete".to_owned(),
        Keysym::Escape => "escape".to_owned(),

        Keysym::Left => "left".to_owned(),
        Keysym::Right => "right".to_owned(),
        Keysym::Up => "up".to_owned(),
        Keysym::Down => "down".to_owned(),
        Keysym::Home => "home".to_owned(),
        Keysym::End => "end".to_owned(),
        Keysym::Insert => "insert".to_owned(),

        _ if modifiers.shift
            && state.get_keymap().key_get_syms_by_level(
                keycode,
                state.key_get_layout(keycode),
                0,
            ) == [Keysym::space] =>
        {
            "space".to_owned()
        }

        _ => {
            let name = xkb::keysym_get_name(key_sym).to_lowercase();
            if key_sym.is_keypad_key() {
                name.replace("kp_", "")
            // The number row can hold other digits or letters. If a second layout has ASCII
            // digits there, ctrl-0..9 emit the control codes of those, like ctrl-[.
            } else if (10..=19).contains(&keycode.raw())
                && key_sym.raw() > 0x7f
                && let Some(key_en) = guess_ascii(keycode, modifiers.shift)
            {
                String::from(key_en)
            } else if let Some(key) = key_utf8.chars().next()
                && key_utf8.len() == 1
                && key.is_ascii()
            {
                if key.is_ascii_graphic() {
                    key_utf8.to_lowercase()
                // map ctrl-a to `a`
                // ctrl-0..9 may emit control codes like ctrl-[, but
                // we don't want to map them to `[`
                } else if key_utf32 <= 0x1f
                    && !name.chars().next().is_some_and(|c| c.is_ascii_digit())
                {
                    let symbol = if key_sym.raw() > 0x7f {
                        ascii_symbol_from_layouts(state, keycode)
                    } else {
                        None
                    };
                    symbol
                        .unwrap_or((key_utf32 as u8 + 0x40) as char)
                        .to_ascii_lowercase()
                        .to_string()
                } else {
                    name
                }
            } else if let Some(key_en) = guess_ascii(keycode, modifiers.shift) {
                String::from(key_en)
            } else {
                // A key without a US symbol is named after the character it types, such as `ü`.
                let mut characters = key_utf8.chars();
                characters
                    .next()
                    .filter(|_| characters.next().is_none())
                    .and_then(key_name_of_character)
                    .unwrap_or(name)
            }
        }
    };
    let key = match key.as_bytes() {
        [letter]
            if letter.is_ascii_alphabetic()
                && key_sym.raw() > 0x7f
                && is_letter_of_another_key(state, keycode, *letter) =>
        {
            let layout = state.key_get_layout(keycode);
            let unmodified = match state.get_keymap().key_get_syms_by_level(keycode, layout, 0) {
                [keysym] => *keysym,
                _ => key_sym,
            };
            unmodified
                .key_char()
                .and_then(key_name_of_character)
                .unwrap_or_else(|| xkb::keysym_get_name(unmodified).to_lowercase())
        }
        [symbol] if modifiers.control && symbol.is_ascii_punctuation() => {
            latin_name_of_symbol_key(state, keycode).map_or(key, String::from)
        }
        _ => key,
    };

    if modifiers.shift {
        // we only include the shift for upper-case letters by convention,
        // so don't include for numbers and symbols, but do include for
        // tab/enter, etc.
        // A digit that types the same with shift, such as 0 on a Japanese keyboard, keeps it.
        if crate::linux::shift_is_part_of_key(&key)
            && !is_digit_without_shifted_character(state, keycode)
        {
            modifiers.shift = false;
        }
    }

    // AltGr is a separate modifier here, so ctrl-alt is always a shortcut and types nothing.
    let types_text = !(modifiers.control && modifiers.alt);
    let key_char = (types_text
        && !key_utf8.is_empty()
        && !key_utf8.bytes().any(|byte| byte.is_ascii_control()))
    .then_some(key_utf8);

    gpui::Keystroke {
        modifiers,
        key,
        key_char,
    }
}

/// The name of a key that types `character`. `ß` is none, because its key types another symbol with
/// Shift.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn key_name_of_character(character: char) -> Option<String> {
    (!character.is_whitespace() && !character.is_control() && character.to_uppercase().count() == 1)
        .then(|| character.to_lowercase().collect())
}

/// Whether the active layout types the Latin `letter` with another key than this one, such as `w`
/// on a Bépo keyboard, where the US W key types `é`.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn is_letter_of_another_key(state: &State, keycode: Keycode, letter: u8) -> bool {
    let keymap = state.get_keymap();
    let layout = state.key_get_layout(keycode);
    let types_letter = |keycode, level| {
        let keysyms = keymap.key_get_syms_by_level(keycode, layout, level);
        matches!(keysyms, [keysym] if keysym.key_char().is_some_and(|character| {
            character.eq_ignore_ascii_case(&char::from(letter))
        }))
    };
    layout != xkb::LAYOUT_INVALID
        && !(0..=1).any(|level| types_letter(keycode, level))
        && (24..=61).any(|other| types_letter(Keycode::new(other), 0))
}

/// Whether this is a digit that the keymap gives no other character for shift.
#[cfg(any(feature = "wayland", feature = "x11"))]
fn is_digit_without_shifted_character(state: &State, keycode: Keycode) -> bool {
    let shift = state.get_keymap().mod_get_index(xkb::MOD_NAME_SHIFT);
    let digits = Keysym::_0.raw()..=Keysym::_9.raw();
    digits.contains(&state.key_get_one_sym(keycode).raw())
        && !state.mod_index_is_consumed(keycode, shift)
}

/// Updates the keystroke of the key press that finished a compose sequence.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn apply_composed_text(
    keystroke: &mut gpui::Keystroke,
    compose_state: &xkb::compose::State,
) {
    let text = compose_state.utf8();
    let mut characters = text.iter().flat_map(|text| text.chars());
    match (characters.next(), characters.next()) {
        // Keys are named after the character they type, except for blank ones.
        (Some(character), None) if !character.is_whitespace() && !character.is_control() => {
            keystroke.key = character.to_lowercase().collect();
            // As in `keystroke_from_xkb`, shift is only kept for keys that have a case.
            if keystroke.key.to_lowercase() == keystroke.key.to_uppercase() {
                keystroke.modifiers.shift = false;
            }
        }
        _ => {
            if let Some(keysym) = compose_state.keysym() {
                keystroke.key = xkb::keysym_get_name(keysym);
            }
        }
    }
    keystroke.key_char = text;
}

/**
 * Returns which symbol the dead key represents
 * <https://developer.mozilla.org/en-US/docs/Web/API/UI_Events/Keyboard_event_key_values#dead_keycodes_for_linux>
 */
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) fn keystroke_underlying_dead_key(keysym: Keysym) -> Option<String> {
    match keysym {
        Keysym::dead_grave => Some("`".to_owned()),
        Keysym::dead_acute => Some("´".to_owned()),
        Keysym::dead_circumflex => Some("^".to_owned()),
        Keysym::dead_tilde => Some("~".to_owned()),
        Keysym::dead_macron => Some("¯".to_owned()),
        Keysym::dead_breve => Some("˘".to_owned()),
        Keysym::dead_abovedot => Some("˙".to_owned()),
        Keysym::dead_diaeresis => Some("¨".to_owned()),
        Keysym::dead_abovering => Some("˚".to_owned()),
        Keysym::dead_doubleacute => Some("˝".to_owned()),
        Keysym::dead_caron => Some("ˇ".to_owned()),
        Keysym::dead_cedilla => Some("¸".to_owned()),
        Keysym::dead_ogonek => Some("˛".to_owned()),
        Keysym::dead_iota => Some("ͅ".to_owned()),
        Keysym::dead_voiced_sound => Some("゙".to_owned()),
        Keysym::dead_semivoiced_sound => Some("゚".to_owned()),
        Keysym::dead_belowdot => Some("̣".to_owned()),
        Keysym::dead_hook => Some("̉".to_owned()),
        Keysym::dead_horn => Some("̛".to_owned()),
        Keysym::dead_stroke => Some("̶".to_owned()),
        Keysym::dead_abovecomma => Some("̓".to_owned()),
        Keysym::dead_abovereversedcomma => Some("ʽ".to_owned()),
        Keysym::dead_doublegrave => Some("̏".to_owned()),
        Keysym::dead_belowring => Some("˳".to_owned()),
        Keysym::dead_belowmacron => Some("̱".to_owned()),
        Keysym::dead_belowcircumflex => Some("ꞈ".to_owned()),
        Keysym::dead_belowtilde => Some("̰".to_owned()),
        Keysym::dead_belowbreve => Some("̮".to_owned()),
        Keysym::dead_belowdiaeresis => Some("̤".to_owned()),
        Keysym::dead_invertedbreve => Some("̑".to_owned()),
        Keysym::dead_belowcomma => Some("̦".to_owned()),
        Keysym::dead_currency => Some("¤".to_owned()),
        Keysym::dead_lowline => None,
        Keysym::dead_aboveverticalline => None,
        Keysym::dead_belowverticalline => None,
        Keysym::dead_longsolidusoverlay => None,
        Keysym::dead_a => None,
        Keysym::dead_A => None,
        Keysym::dead_e => None,
        Keysym::dead_E => None,
        Keysym::dead_i => None,
        Keysym::dead_I => None,
        Keysym::dead_o => None,
        Keysym::dead_O => None,
        Keysym::dead_u => None,
        Keysym::dead_U => None,
        Keysym::dead_small_schwa => Some("ə".to_owned()),
        Keysym::dead_capital_schwa => Some("Ə".to_owned()),
        Keysym::dead_greek => Some("µ".to_owned()),
        _ => None,
    }
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn modifiers_from_xkb(keymap_state: &State) -> gpui::Modifiers {
    let shift = keymap_state.mod_name_is_active(xkb::MOD_NAME_SHIFT, xkb::STATE_MODS_EFFECTIVE);
    let alt = keymap_state.mod_name_is_active(xkb::MOD_NAME_ALT, xkb::STATE_MODS_EFFECTIVE);
    let control = keymap_state.mod_name_is_active(xkb::MOD_NAME_CTRL, xkb::STATE_MODS_EFFECTIVE);
    let platform = keymap_state.mod_name_is_active(xkb::MOD_NAME_LOGO, xkb::STATE_MODS_EFFECTIVE);
    gpui::Modifiers {
        shift,
        alt,
        control,
        platform,
        function: false,
    }
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn capslock_from_xkb(keymap_state: &State) -> gpui::Capslock {
    let on = keymap_state.mod_name_is_active(xkb::MOD_NAME_CAPS, xkb::STATE_MODS_EFFECTIVE);
    gpui::Capslock { on }
}

/// Resolve a Linux `dev_t` to PCI vendor/device IDs via sysfs, returning a
/// [`CompositorGpuHint`] that the GPU adapter selection code can use to
/// prioritize the compositor's rendering device.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(super) fn compositor_gpu_hint_from_dev_t(
    dev: u64,
) -> Option<gpui_renderer_wgpu::CompositorGpuHint> {
    fn dev_major(dev: u64) -> u32 {
        ((dev >> 8) & 0xfff) as u32 | (((dev >> 32) & !0xfff) as u32)
    }

    fn dev_minor(dev: u64) -> u32 {
        (dev & 0xff) as u32 | (((dev >> 12) & !0xff) as u32)
    }

    fn read_sysfs_hex_id(path: &str) -> Option<u32> {
        let content = std::fs::read_to_string(path).ok()?;
        let trimmed = content.trim().trim_prefix("0x");
        u32::from_str_radix(trimmed, 16).ok()
    }

    let major = dev_major(dev);
    let minor = dev_minor(dev);

    let vendor_path = format!("/sys/dev/char/{major}:{minor}/device/vendor");
    let device_path = format!("/sys/dev/char/{major}:{minor}/device/device");

    let vendor_id = read_sysfs_hex_id(&vendor_path)?;
    let device_id = read_sysfs_hex_id(&device_path)?;

    log::info!(
        "Compositor GPU hint: vendor={:#06x}, device={:#06x} (from dev {major}:{minor})",
        vendor_id,
        device_id,
    );

    Some(gpui_renderer_wgpu::CompositorGpuHint {
        vendor_id,
        device_id,
    })
}

#[cfg(any(feature = "wayland", feature = "x11"))]
async fn inhibit_idle_sleep(reason: String, executor: BackgroundExecutor) -> Result<ActivityGuard> {
    let proxy = InhibitProxy::new()
        .await
        .context("Idle sleep prevention portal is unavailable")?;
    let request = proxy
        .inhibit(
            None,
            InhibitFlags::SUSPEND,
            InhibitOptions::default().set_reason(reason.as_str()),
        )
        .await
        .context("Failed to request idle sleep prevention")?;
    request
        .response()
        .context("Idle sleep prevention request was rejected")?;
    Ok(release_on_drop(request, executor))
}

#[cfg(any(feature = "wayland", feature = "x11"))]
fn release_on_drop(request: Request<()>, executor: BackgroundExecutor) -> ActivityGuard {
    ActivityGuard::new(move || {
        executor
            .spawn(async move {
                request
                    .close()
                    .await
                    .context("Failed to release idle sleep prevention")
                    .log_err();
            })
            .detach();
    })
}

#[cfg(any(feature = "wayland", feature = "x11"))]
async fn await_idle_sleep_prevention(
    guard_rx: oneshot::Receiver<Result<ActivityGuard>>,
    executor: &BackgroundExecutor,
) -> Result<ActivityGuard> {
    match futures::future::select(guard_rx, executor.timer(Duration::from_secs(10))).await {
        futures::future::Either::Left((Ok(result), _)) => result,
        futures::future::Either::Left((Err(_), _)) => {
            Err(anyhow!("Idle sleep prevention request was abandoned"))
        }
        futures::future::Either::Right(_) => Err(anyhow!(
            "Idle sleep prevention acquisition timed out after 10 seconds"
        )),
    }
}

/// The [`gpui::PinchEvent::delta`] between two scales of a pinch, which X11 and Wayland both
/// report relative to its start.
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) fn pinch_delta(previous_scale: f32, scale: f32) -> f32 {
    if previous_scale > 0.0 {
        scale / previous_scale - 1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "wayland", feature = "x11"))]
    use gpui::{Point, px};

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn a_drag_of_files_takes_the_release_of_its_button() {
        let [left, right] = [MouseButton::Left, MouseButton::Right];
        let mut pressed = PressedButtons::default();
        for button in [left, right] {
            let down = gpui::MouseDownEvent {
                button,
                ..Default::default()
            };
            pressed.follow(&PlatformInput::MouseDown(down), false);
        }
        pressed.follow(&PlatformInput::FileDrop(FileDropEvent::Ended), false);
        // A dialog blocks the window now, and only the right button went down in it.
        let mut is_released = |button| {
            let up = gpui::MouseUpEvent {
                button,
                ..Default::default()
            };
            pressed.follow(&PlatformInput::MouseUp(up), true)
        };
        assert!(!is_released(left));
        assert!(is_released(right));
    }

    #[test]
    fn an_appimage_restarts_as_the_image() {
        let program = |executable: &str, image: &str, folder: &str| {
            let image = (!image.is_empty()).then(|| image.into());
            let folder = (!folder.is_empty()).then(|| folder.into());
            restart_program(executable.into(), image, folder)
        };
        let image = "/home/me/App.AppImage";
        let folder = "/tmp/.mount_App123";
        let inside = "/tmp/.mount_App123/usr/bin/app";
        assert_eq!(program(inside, image, folder), Path::new(image));
        // A program that a terminal in an AppImage started has the variables of that image.
        assert_eq!(
            program("/usr/bin/app", image, folder),
            Path::new("/usr/bin/app")
        );
        assert_eq!(program(inside, "", folder), Path::new(inside));
        assert_eq!(program(inside, image, ""), Path::new(inside));
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn pinch_delta_is_relative_to_the_previous_scale() {
        assert_eq!(pinch_delta(1.0, 1.5), 0.5);
        assert_eq!(pinch_delta(4.0, 5.0), 0.25);
        assert_eq!(pinch_delta(4.0, 3.0), -0.25);
    }

    #[test]
    fn power_mode_callbacks_can_reenter_and_replace_themselves() -> anyhow::Result<()> {
        let event_loop = EventLoop::<()>::try_new()?;
        let (common, _, _) = LinuxCommon::new(event_loop.get_signal());
        let common = Rc::new(RefCell::new(common));
        let calls = Rc::new(RefCell::new(Vec::new()));
        let callbacks = common.borrow().callbacks.clone();
        callbacks.power_mode_change.set(Box::new({
            let common = Rc::downgrade(&common);
            let calls = calls.clone();
            move || {
                let common = common.upgrade().expect("common is alive");
                calls.borrow_mut().push((common.borrow().power_mode, false));
                let callbacks = common.borrow().callbacks.clone();
                callbacks.power_mode_change.set(Box::new({
                    let common = Rc::downgrade(&common);
                    let calls = calls.clone();
                    move || {
                        let common = common.upgrade().expect("common is alive");
                        calls.borrow_mut().push((common.borrow().power_mode, true));
                    }
                }));
            }
        }));
        // Repeated reports of the same mode must not invoke the callback again.
        for mode in [
            PowerMode::LowPower,
            PowerMode::LowPower,
            PowerMode::Balanced,
        ] {
            LinuxCommon::handle_system_power_event(&common, SystemPowerEvent::ModeChanged(mode));
        }
        assert_eq!(
            *calls.borrow(),
            [(PowerMode::LowPower, false), (PowerMode::Balanced, true)]
        );
        Ok(())
    }

    #[test]
    fn credential_key_holds_one_username() -> Result<()> {
        async fn usernames(keyring: &oo7::Keyring, key: &str) -> Result<Vec<String>> {
            let mut usernames = Vec::new();
            for item in keyring
                .search_items(&[(CREDENTIAL_KEY_ATTRIBUTE, key)])
                .await?
            {
                usernames.extend(item.attributes().await?.remove("username"));
            }
            usernames.sort();
            Ok(usernames)
        }

        let directory = env::temp_dir().join(format!("gpui-credentials-{}", std::process::id()));
        async_io::block_on(async {
            let keyring = oo7::Keyring::sandboxed_with_path(
                directory.join("test.keyring"),
                oo7::Secret::text("keyring password"),
            )
            .await?;
            write_keyring_credentials(&keyring, "other", "carol", b"3".to_vec()).await?;
            write_keyring_credentials(&keyring, "service", "alice", b"1".to_vec()).await?;
            write_keyring_credentials(&keyring, "service", "bob", b"2".to_vec()).await?;
            assert_eq!(usernames(&keyring, "service").await?, ["bob"]);

            // Earlier releases left an item for every username written.
            keyring
                .create_item(
                    "service",
                    &[(CREDENTIAL_KEY_ATTRIBUTE, "service"), ("username", "alice")],
                    b"1".to_vec(),
                    true,
                )
                .await?;
            delete_keyring_credentials(&keyring, "service").await?;
            assert_eq!(usernames(&keyring, "service").await?, [""; 0]);
            assert_eq!(usernames(&keyring, "other").await?, ["carol"]);
            anyhow::Ok(())
        })?;
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    fn xkb_state(layout: &str, shift: bool) -> State {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_names(
            &context,
            "",
            "pc105",
            layout,
            "",
            None,
            xkb::COMPILE_NO_FLAGS,
        )
        .expect("test keymap should compile");
        let mut state = State::new(&keymap);
        if shift {
            let shift = keymap.mod_get_index(xkb::MOD_NAME_SHIFT);
            state.update_mask(1 << shift, 0, 0, 0, 0, 0);
        }
        state
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn non_latin_layout_maps_shifted_comma_and_period_to_angle_brackets() {
        let state = xkb_state("ru", true);
        for (key_name, key, key_char) in [("AB08", "<", "Б"), ("AB09", ">", "Ю")] {
            let keycode = state.get_keymap().key_by_name(key_name).unwrap();
            let keystroke = keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode);
            assert_eq!(keystroke.key, key);
            assert_eq!(keystroke.key_char.as_deref(), Some(key_char));
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn control_shortcuts_report_non_ascii_characters_unless_alt_is_held() {
        let state = xkb_state("de", false);
        let keycode = state.get_keymap().key_by_name("AC10").unwrap();
        for (modifiers, key_char) in [
            (gpui::Modifiers::control(), Some("ö")),
            (gpui::Modifiers::alt(), Some("ö")),
            (
                gpui::Modifiers {
                    control: true,
                    alt: true,
                    ..Default::default()
                },
                None,
            ),
        ] {
            let keystroke = keystroke_from_xkb(&state, modifiers, keycode);
            assert_eq!(keystroke.key, ";");
            assert_eq!(keystroke.modifiers, modifiers);
            assert_eq!(keystroke.key_char.as_deref(), key_char, "{modifiers:?}");
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn guess_ascii_matches_the_us_layout() {
        for shift in [false, true] {
            let state = xkb_state("us", shift);
            for keycode in (0..=255).map(Keycode::new) {
                if let Some(guess) = guess_ascii(keycode, shift) {
                    let keystroke = keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode);
                    assert_eq!(keystroke.key, guess.to_string(), "{keycode:?} {shift}");
                }
            }
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    const OPENED_ENV: &str = "GPUI_TEST_OPENED";

    /// The portal and the launchers come from the environment, so this runs in a child process
    /// with a private bus and its own `xdg-open`.
    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn revealing_a_path_falls_back_to_opening_its_folder() -> Result<()> {
        use std::{fs, os::unix::fs::PermissionsExt as _};

        if let Some(opened) = env::var_os(OPENED_ENV) {
            check_revealed_folders(Path::new(&opened));
            return Ok(());
        }

        let directory = env::temp_dir().join(format!("gpui-reveal-{}", std::process::id()));
        fs::create_dir_all(&directory)?;
        fs::write(directory.join("file"), "")?;
        std::os::unix::fs::symlink("missing", directory.join("dangling"))?;
        let launcher = directory.join("xdg-open");
        fs::write(
            &launcher,
            format!("#!/bin/sh\nprintf %s \"$1\" >\"${OPENED_ENV}\"\n"),
        )?;
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755))?;
        let opened = directory.join("opened");

        let mut search_path = directory.clone().into_os_string();
        search_path.push(":");
        search_path.push(env::var_os("PATH").unwrap_or_default());
        let module = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, module)| module);
        let test_name = format!("{module}::revealing_a_path_falls_back_to_opening_its_folder");
        #[allow(
            clippy::disallowed_methods,
            reason = "the test thread has nothing else to do while the children run"
        )]
        let output = {
            assert!(new_std_command("mkfifo").arg(&opened).status()?.success());
            new_std_command("dbus-run-session")
                .arg("--")
                .arg(env::current_exe()?)
                .args(["--exact", &test_name, "--nocapture"])
                .env(OPENED_ENV, &opened)
                .env("PATH", search_path)
                .output()?
        };
        fs::remove_dir_all(&directory)?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(())
    }

    /// A portal that has no program to show a folder with.
    #[cfg(any(feature = "wayland", feature = "x11"))]
    struct RefusingPortal;

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[ashpd::zbus::interface(name = "org.freedesktop.portal.OpenURI", crate = "ashpd::zbus")]
    impl RefusingPortal {
        #[zbus(property, name = "version")]
        fn version(&self) -> u32 {
            4
        }

        async fn open_directory(
            &self,
            #[zbus(connection)] connection: &ashpd::zbus::Connection,
            #[zbus(header)] header: ashpd::zbus::message::Header<'_>,
            _parent_window: String,
            _file: ashpd::zbus::OwnedFd,
            options: gpui_util::collections::FxHashMap<String, ashpd::zbus::OwnedVariant>,
        ) -> ashpd::zbus::fdo::Result<ashpd::zbus::OwnedObjectPath> {
            const OTHER: u32 = 2;
            let sender = header.sender().expect("a bus names the sender");
            let token: &str = options["handle_token"]
                .downcast_ref()
                .expect("the token is a string");
            let request = format!(
                "/org/freedesktop/portal/desktop/request/{}/{token}",
                sender.trim_start_matches(':').replace('.', "_"),
            );
            let request =
                ashpd::zbus::OwnedObjectPath::try_from(request).expect("a valid object path");
            let results =
                gpui_util::collections::FxHashMap::<&str, ashpd::zbus::Variant>::default();
            connection
                .emit_signal(
                    Some(sender),
                    &request,
                    "org.freedesktop.portal.Request",
                    "Response",
                    &(OTHER, results),
                )
                .await?;
            Ok(request)
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[expect(
        clippy::disallowed_methods,
        reason = "real D-Bus I/O requires a wall-clock timeout, not a GPUI scheduler timer"
    )]
    fn check_revealed_folders(opened: &Path) {
        use futures::future::{Either, select};
        use std::pin::pin;

        let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
        let executor = platform.foreground_executor().background_executor();
        let directory = opened.parent().expect("a file in a directory");
        let scenario = pin!(async {
            let _portal = ashpd::zbus::connection::Builder::session()
                .serve_at("/org/freedesktop/portal/desktop", RefusingPortal)
                .name("org.freedesktop.portal.Desktop")
                .build()
                .await
                .expect("serve the portal");
            for name in ["file", "dangling"] {
                reveal_path_internal(
                    executor.clone(),
                    directory.join(name),
                    None,
                    GraphicalEnvironment::detect(),
                );
                let opened = opened.to_owned();
                let folder = executor
                    .spawn_blocking(move || std::fs::read_to_string(opened))
                    .await
                    .expect("read what xdg-open got");
                assert_eq!(Path::new(&folder), directory, "{name}");
            }
        });
        let timeout = async_io::Timer::after(Duration::from_secs(15));
        if let Either::Right(_) = async_io::block_on(select(scenario, timeout)) {
            panic!("timed out waiting for xdg-open");
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    const OPEN_PROGRAMS_ENV: &str = "GPUI_TEST_OPEN_PROGRAMS";

    /// `xdg-open` is found in the environment, so this runs in a child process that has its own.
    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn programs_opened_with_the_system_leave_the_background_threads_free() -> Result<()> {
        use std::{fs, os::unix::fs::PermissionsExt as _, process::Stdio};

        if env::var_os(OPEN_PROGRAMS_ENV).is_some() {
            check_background_tasks_run_while_programs_are_open();
            return Ok(());
        }

        let directory = env::temp_dir().join(format!("gpui-open-{}", std::process::id()));
        fs::create_dir_all(&directory)?;
        // Without a desktop environment, `xdg-open` runs the program itself and waits for it.
        // These run until this process closes the input that they inherit.
        let launcher = directory.join("xdg-open");
        fs::write(&launcher, "#!/bin/sh\nexec cat >/dev/null 2>&1\n")?;
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755))?;

        let mut search_path = directory.clone().into_os_string();
        search_path.push(":");
        search_path.push(env::var_os("PATH").unwrap_or_default());
        let module = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, module)| module);
        let test_name =
            format!("{module}::programs_opened_with_the_system_leave_the_background_threads_free");
        #[allow(
            clippy::disallowed_methods,
            reason = "the test thread has nothing else to do while the child runs"
        )]
        let mut child = new_std_command(env::current_exe()?)
            .args(["--exact", &test_name, "--nocapture"])
            .env(OPEN_PROGRAMS_ENV, "1")
            .env("PATH", search_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let programs_input = child.stdin.take();
        let output = child.wait_with_output()?;
        drop(programs_input);
        fs::remove_dir_all(&directory)?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(())
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[expect(
        clippy::disallowed_methods,
        reason = "real processes require a wall-clock timeout, not a GPUI scheduler timer"
    )]
    fn check_background_tasks_run_while_programs_are_open() {
        use futures::future::{Either, select};

        let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
        let threads = std::thread::available_parallelism().map_or(2, |threads| threads.get());
        for _ in 0..=threads {
            platform.open_with_system(Path::new("report.pdf"));
        }
        let task = platform
            .foreground_executor()
            .background_executor()
            .spawn(async {});
        let timeout = async_io::Timer::after(Duration::from_secs(15));
        if let Either::Right(_) = async_io::block_on(select(task, timeout)) {
            panic!("the open programs occupy every background thread");
        }
    }

    #[test]
    fn quit_during_launch_stops_the_run_loop() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        platform.set_initial_windowing(WindowingRequest::Headless);
        let quit_ignored = Rc::new(std::cell::Cell::new(false));
        platform.run(Box::new({
            let platform = platform.clone();
            let quit_ignored = quit_ignored.clone();
            move || {
                platform.quit();
                // A task spawned by a task runs in a later turn of the loop. It stops a loop
                // that `quit` didn't, so that the test fails instead of hanging.
                let signal = platform.common.borrow().signal.clone();
                let executor = platform.foreground_executor();
                executor
                    .clone()
                    .spawn(async move {
                        executor
                            .spawn(async move {
                                quit_ignored.set(true);
                                signal.stop();
                            })
                            .detach();
                    })
                    .detach();
            }
        }));
        assert!(!quit_ignored.get());
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn dead_keys_show_their_combining_mark_once() {
        let shown = [
            Keysym::dead_belowdot,
            Keysym::dead_stroke,
            Keysym::dead_abovecomma,
        ]
        .map(keystroke_underlying_dead_key);
        let marks = ["\u{323}", "\u{336}", "\u{313}"].map(|mark| Some(mark.to_owned()));
        assert_eq!(shown, marks);
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn dead_keys_show_the_mark_they_compose() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let mut compose = ComposeLoader::from_env(&context, |_| None)
            .load()
            .expect("a compose table should load");
        for (dead_key, composed, mark) in [
            // a with U+0309 COMBINING HOOK ABOVE
            (Keysym::dead_hook, "\u{1ea3}", "\u{309}"),
            // a with U+0311 COMBINING INVERTED BREVE
            (Keysym::dead_invertedbreve, "\u{203}", "\u{311}"),
        ] {
            compose.reset();
            compose.feed(dead_key);
            compose.feed(Keysym::a);
            assert_eq!(compose.utf8().as_deref(), Some(composed));
            assert_eq!(
                keystroke_underlying_dead_key(dead_key).as_deref(),
                Some(mark),
                "{dead_key:?}"
            );
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn rejects_null_xkb_context() {
        let context = unsafe {
            // libxkbcommon permits unref on null, matching the value returned by Context::new on failure.
            xkb::Context::from_raw_ptr(std::ptr::null_mut())
        };
        let error = validate_xkb_context(context)
            .err()
            .expect("null XKB context should be rejected");

        assert_eq!(
            error.to_string(),
            "libxkbcommon failed to create an XKB context"
        );
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn compose_table_follows_the_character_type_locale() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        // Brazilian Portuguese composes dead_acute and c differently from English.
        let brazil = "pt_BR.UTF-8";
        let english = "en_US.UTF-8";
        let cases: [(&[(&str, &str)], &str); 7] = [
            (&[("LANG", brazil)], "ç"),
            (&[("LC_ALL", brazil), ("LC_CTYPE", english)], "ç"),
            (&[("LC_CTYPE", brazil), ("LANG", english)], "ç"),
            (&[("LC_ALL", ""), ("LC_CTYPE", ""), ("LANG", brazil)], "ç"),
            (&[("LC_ALL", english), ("LANG", brazil)], "ć"),
            (&[("LANG", "xx_XX.UTF-8")], "ć"),
            (&[], "ć"),
        ];
        for (vars, expected) in cases {
            let mut state = ComposeLoader::from_env(&context, |name| {
                vars.iter()
                    .find(|(var, _)| *var == name)
                    .map(|(_, value)| OsString::from(value))
            })
            .load()
            .expect("a compose table should load");
            state.feed(Keysym::dead_acute);
            state.feed(Keysym::c);
            assert_eq!(state.utf8().as_deref(), Some(expected), "{vars:?}");
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn changing_windows_starts_a_new_click_sequence() {
        let mut clicks = ClickState::default();
        let a = WindowId::from(1);
        let b = WindowId::from(2);
        let position = Point::new(px(20.), px(40.));

        let counts =
            [a, b, b, a, a, a].map(|window| clicks.press(window, MouseButton::Left, position, 0));
        assert_eq!(counts, [1, 1, 2, 1, 2, 3]);
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn consecutive_clicks_require_the_same_button_nearby_and_in_time() {
        let mut clicks = ClickState::default();
        let window = WindowId::from(1);
        let here = Point::new(px(20.), px(40.));
        let there = Point::new(px(60.), px(40.));

        // The timestamps wrap around between the presses.
        let start = u32::MAX - 100;
        assert_eq!(clicks.press(window, MouseButton::Left, here, start), 1);
        assert_eq!(clicks.press(window, MouseButton::Right, here, start), 1);
        assert_eq!(clicks.press(window, MouseButton::Right, there, start), 1);
        let in_time = start.wrapping_add(399);
        assert_eq!(clicks.press(window, MouseButton::Right, there, in_time), 2);
        let late = in_time + 400;
        assert_eq!(clicks.press(window, MouseButton::Right, there, late), 1);
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn the_desktop_decides_how_long_a_double_click_takes() {
        let window = WindowId::from(1);
        let here = Point::new(px(20.), px(40.));
        let counts = |interval| {
            let mut clicks = ClickState::default();
            clicks.set_limits(interval, None);
            [0, 800, 1500, 2300].map(|time| clicks.press(window, MouseButton::Left, here, time))
        };
        assert_eq!(counts(None), [1, 1, 1, 1]);
        assert_eq!(counts(Some(Duration::from_millis(1000))), [1, 2, 3, 4]);
        assert_eq!(counts(Some(Duration::from_millis(100))), [1, 1, 1, 1]);
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn the_desktop_decides_how_far_a_double_click_may_move() {
        let window = WindowId::from(1);
        let counts = |distance| {
            let mut clicks = ClickState::default();
            clicks.set_limits(None, distance);
            [px(0.), px(8.), px(30.), px(60.)]
                .map(|x| clicks.press(window, MouseButton::Left, Point::new(x, px(40.)), 0))
        };
        assert_eq!(counts(None), [1, 1, 1, 1]);
        assert_eq!(counts(Some(px(10.))), [1, 2, 1, 1]);
        assert_eq!(counts(Some(px(40.))), [1, 2, 3, 4]);
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn test_is_within_click_distance() {
        let zero = Point::new(px(0.0), px(0.0));
        assert!(is_within_click_distance(zero, Point::new(px(5.0), px(5.0))));
        assert!(is_within_click_distance(
            zero,
            Point::new(px(-4.9), px(5.0))
        ));
        assert!(is_within_click_distance(
            Point::new(px(3.0), px(2.0)),
            Point::new(px(-2.0), px(-2.0))
        ));
        assert!(!is_within_click_distance(
            zero,
            Point::new(px(5.0), px(5.1))
        ),);
    }

    #[test]
    fn deleted_suffix_is_stripped_only_when_nothing_has_that_path() {
        for (reported, exists, expected) in [
            ("/opt/app/app (deleted)", false, "/opt/app/app"),
            // A file whose name really ends that way.
            ("/opt/app/app (deleted)", true, "/opt/app/app (deleted)"),
            ("/opt/app/app", false, "/opt/app/app"),
        ] {
            assert_eq!(
                strip_deleted_suffix(PathBuf::from(reported), |_| exists),
                PathBuf::from(expected),
                "{reported}, exists: {exists}"
            );
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn uri_lists_only_yield_the_paths_of_local_files() {
        let uri_list = "file:///tmp/a%20b.txt\r\n\
                        trash:///deleted.txt\r\n\
                        trash:/0-deleted.txt\r\n\
                        recent:///1234\r\n\
                        https://example.invalid/page\r\n\
                        file:///tmp/c.txt\r\n";
        assert_eq!(
            paths_from_uri_list(uri_list).as_slice(),
            [PathBuf::from("/tmp/a b.txt"), PathBuf::from("/tmp/c.txt")]
        );
    }

    #[cfg(any(feature = "x11", feature = "wayland"))]
    #[test]
    fn is_utf8_plain_text_accepts_valid_mime_parameters() {
        for mime_type in [
            "text/plain;charset=utf-8",
            "text/plain; charset=UTF-8",
            "Text/Plain; Charset=\"utf-8\"",
            " text/plain ; charset=utf-8 ",
            "\tTEXT/PLAIN\t;\tcharset\t=\t\"UTF-8\"\t",
            "text/plain; charset=utf-8; format=flowed",
            "text/plain; format=flowed; charset=utf-8",
            "text/plain; charset=\"utf-8\"; delsp=yes",
            "text/plain; charset = utf-8",
            "text/plain; charset = \"utf-8\"",
            "text/plain; charset=utf-8;",
            "text/plain;; charset=utf-8; ; format=flowed;",
            "text/plain; note=\"a;b\"; charset=utf-8",
            "text/plain; note=\"a\\\"b;c\"; charset=utf-8",
            "text/plain; note=\"a\\\\\"; charset=utf-8",
            "text/plain; note=\"\"; charset=utf-8",
            "text/plain; charset=\"utf\\-8\"",
        ] {
            assert!(
                is_utf8_plain_text(mime_type),
                "expected true for {mime_type:?}"
            );
        }
    }

    #[cfg(any(feature = "x11", feature = "wayland"))]
    #[test]
    fn is_utf8_plain_text_rejects_invalid_or_non_utf8_mime_types() {
        for mime_type in [
            "text/plain",
            "text/plain;",
            "text/plain; ;",
            "text/html; charset=utf-8",
            "text/plain; charset=utf-8-sig",
            "text/plain; charset=\"utf-8-sig\"",
            "text/plain; charset=latin1",
            "text/plain; charset=\" utf-8 \"",
            "text/plain; x=charset=utf-8",
            "text/plain; note=\"a; charset=utf-8\"",
            "text/plain; note=\"a\\\"; charset=utf-8\"",
            "text/plain; note=\"a\\\"; charset=utf-8",
            "text/plain; charset=\"utf-8",
            "text/plain; charset=\"utf-8\\\"",
            "text/plain; charset=\"utf-8\\\\\"",
            "text/plain; charset=utf-8; note=\"unclosed",
            "text/plain; charset=\"utf-8\"extra",
            "text/plain; note=\"a;b\"extra; charset=utf-8",
            "text/plain; charset=utf-8; charset=latin1",
            "text/plain; charset=latin1; charset=utf-8",
            "text/plain; charset=utf-8; charset=utf-8",
            "text/plain; charset=",
            "text/plain; broken; charset=utf-8",
            "text/plain; =utf-8; charset=utf-8",
            "text/plain; charset=utf-8\n",
        ] {
            assert!(
                !is_utf8_plain_text(mime_type),
                "expected false for {mime_type:?}"
            );
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn shifted_comma_and_period_keep_their_shortcut_names_on_a_russian_layout() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_names(
            &context,
            "",
            "pc105",
            "ru",
            "",
            None,
            xkb::COMPILE_NO_FLAGS,
        )
        .expect("Russian keymap should compile");
        let mut state = State::new(&keymap);
        state.update_key(keymap.key_by_name("LFSH").unwrap(), xkb::KeyDirection::Down);

        for (name, shortcut, text) in [("AB08", "<", "Б"), ("AB09", ">", "Ю")] {
            let keycode = keymap.key_by_name(name).unwrap();
            let stroke = keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode);
            assert_eq!(stroke.key, shortcut, "{name}");
            assert!(!stroke.modifiers.shift);
            assert_eq!(stroke.key_char.as_deref(), Some(text));
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn ctrl_shortcuts_with_symbols_match_the_latin_layout() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let shortcuts = |layouts: &str, active| {
            let keymap = xkb::Keymap::new_from_names(
                &context,
                "",
                "pc105",
                layouts,
                "",
                None,
                xkb::COMPILE_NO_FLAGS,
            )
            .expect("test keymap should compile");
            let modifier = |name| 1 << keymap.mod_get_index(name);
            let control = modifier(xkb::MOD_NAME_CTRL);
            let shift = modifier(xkb::MOD_NAME_SHIFT);
            let mut state = State::new(&keymap);
            let mut shortcuts = Vec::new();
            for held in [control, control | shift] {
                state.update_mask(held, 0, 0, 0, 0, active);
                for name in ["TLDE", "AD11", "AD12", "AD01"] {
                    let keycode = keymap.key_by_name(name).expect("key should exist");
                    shortcuts.push(
                        keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode)
                            .unparse(gpui::OperatingSystem::Linux),
                    );
                }
            }
            shortcuts
        };

        let expected = [
            "ctrl-`",
            "ctrl-[",
            "ctrl-]",
            "ctrl-q",
            "ctrl-~",
            "ctrl-{",
            "ctrl-}",
            "ctrl-shift-q",
        ];
        for (layouts, active) in [("us", 0), ("ru", 0), ("us,ru", 1)] {
            assert_eq!(shortcuts(layouts, active), expected, "{layouts}");
        }
        // The Latin layout decides where the symbols are.
        assert_eq!(shortcuts("us(dvorak),ru", 1), shortcuts("us(dvorak)", 0));
        // The Amharic layout leaves the first key without symbols.
        assert_eq!(shortcuts("et", 0)[0], "ctrl-`");
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn accented_letters_are_not_shortcuts_of_the_latin_letter_in_their_place() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        for (layouts, variants, active, keys) in [
            ("fr", "bepo", 0, &[("AD02", "é"), ("AD12", "w")][..]),
            ("us,fr", ",bepo", 1, &[("AD02", "é"), ("AD12", "w")]),
            ("de", "neo", 0, &[("AB03", "ä"), ("AD04", "c")]),
            ("se", "dvorak", 0, &[("AD01", "å"), ("AB02", "q")]),
            ("us", "dvorak-intl", 0, &[("AD01", "dead_acute")]),
            // Without a Latin letter elsewhere, the US letter names the key.
            ("ru", "", 0, &[("AD02", "w"), ("AB03", "c")]),
            // The other key types `I` with Shift, so both of them are that letter.
            ("tr", "", 0, &[("AD08", "i"), ("AC11", "i")]),
            // Another key types `x` only with Shift, so the shortcut would have no key.
            ("iq", "ku_ara", 0, &[("AB02", "x")]),
            ("la", "stea", 0, &[("AB02", "x")]),
        ] {
            let keymap = xkb::Keymap::new_from_names(
                &context,
                "",
                "pc105",
                layouts,
                variants,
                None,
                xkb::COMPILE_NO_FLAGS,
            )
            .expect("test keymap should compile");
            let control = 1 << keymap.mod_get_index(xkb::MOD_NAME_CTRL);
            let mut state = State::new(&keymap);
            state.update_mask(control, 0, 0, 0, 0, active);
            for (name, key) in keys {
                let keycode = keymap.key_by_name(name).expect("key should exist");
                let keystroke = keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode);
                assert_eq!(keystroke.key, *key, "{layouts}({variants}) {name}");
            }
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn keypad_operator_keys_are_named_after_their_symbol() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let cases: [(&str, &[(&str, &str)]); 2] = [
            (
                "us",
                &[
                    ("KPAD", "+"),
                    ("KPSU", "-"),
                    ("KPMU", "*"),
                    ("KPDV", "/"),
                    ("KPDL", "."),
                    ("KPEQ", "="),
                ],
            ),
            // The German keypad types a decimal comma.
            ("de", &[("KPDL", ",")]),
        ];
        for (layout, keys) in cases {
            let keymap = xkb::Keymap::new_from_names(
                &context,
                "",
                "pc105",
                layout,
                "",
                None,
                xkb::COMPILE_NO_FLAGS,
            )
            .expect("test keymap should compile");
            let mut state = State::new(&keymap);
            let num_lock = 1 << keymap.mod_get_index(xkb::MOD_NAME_NUM);
            state.update_mask(0, 0, num_lock, 0, 0, 0);

            for (key_name, expected) in keys {
                let keycode = keymap
                    .key_by_name(key_name)
                    .expect("keypad key should exist");
                let keystroke = keystroke_from_xkb(&state, gpui::Modifiers::default(), keycode);
                assert_eq!(keystroke.key, *expected, "{layout} {key_name}");
                assert_eq!(keystroke.key_char.as_deref(), Some(*expected));
            }
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn number_row_shortcuts_use_ascii_digits_on_every_layout() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        for (layouts, active, first) in [
            ("us,ir", 1, "1"),
            ("ir", 0, "1"),
            ("in", 0, "1"),
            ("bd", 0, "1"),
            ("th", 0, "1"),
            ("us,th", 1, "1"),
            ("us,kz", 1, "1"),
            ("cz", 0, "+"),
        ] {
            let keymap = xkb::Keymap::new_from_names(
                &context,
                "",
                "pc105",
                layouts,
                "",
                None,
                xkb::COMPILE_NO_FLAGS,
            )
            .expect("test keymap should compile");
            let mut state = State::new(&keymap);
            let control = 1 << keymap.mod_get_index(xkb::MOD_NAME_CTRL);
            state.update_mask(control, 0, 0, 0, 0, active);

            let keys: Vec<_> = (1..=10)
                .map(|position| {
                    let keycode = keymap
                        .key_by_name(&format!("AE{position:02}"))
                        .expect("number row key should exist");
                    keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode).key
                })
                .collect();
            let expected = [first, "2", "3", "4", "5", "6", "7", "8", "9", "0"];
            assert_eq!(keys, expected, "{layouts}");
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn keys_without_a_us_symbol_are_named_after_their_character() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        for (layout, key_name, binding, held_names) in [
            ("hu", "AE11", "alt-ü", &[xkb::MOD_NAME_ALT][..]),
            (
                "hu",
                "AE11",
                "alt-shift-ü",
                &[xkb::MOD_NAME_ALT, xkb::MOD_NAME_SHIFT],
            ),
            ("hu", "AE11", "ctrl-ü", &[xkb::MOD_NAME_CTRL]),
            ("hu", "AE12", "alt-ó", &[xkb::MOD_NAME_ALT]),
            ("is", "AE11", "alt-ö", &[xkb::MOD_NAME_ALT]),
            ("es", "AE12", "alt-¡", &[xkb::MOD_NAME_ALT]),
        ] {
            let keymap = xkb::Keymap::new_from_names(
                &context,
                "",
                "pc105",
                layout,
                "",
                None,
                xkb::COMPILE_NO_FLAGS,
            )
            .expect("test keymap should compile");
            let mut state = State::new(&keymap);
            let held = held_names
                .iter()
                .fold(0, |held, name| held | 1 << keymap.mod_get_index(name));
            state.update_mask(held, 0, 0, 0, 0, 0);
            let keycode = keymap.key_by_name(key_name).expect("the key exists");
            let typed = keystroke_from_xkb(&state, modifiers_from_xkb(&state), keycode);
            let binding = gpui::Keystroke::parse(binding).expect(binding);
            assert_eq!(
                (typed.key, typed.modifiers),
                (binding.key, binding.modifiers),
                "{layout} {key_name}"
            );
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    mod idle_sleep_prevention {
        use super::super::await_idle_sleep_prevention;
        use anyhow::{Result, anyhow};
        use futures::channel::oneshot;
        use gpui::{ActivityGuard, TestAppContext};
        use std::{
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering::SeqCst},
            },
            time::Duration,
        };

        #[gpui::test]
        async fn guard_passes_through_and_releases_on_drop(cx: &mut TestAppContext) {
            let released = Arc::new(AtomicUsize::new(0));
            let (guard_tx, guard_rx) = oneshot::channel();
            assert!(guard_tx.send(Ok(release_guard(released.clone()))).is_ok());
            let guard = await_idle_sleep_prevention(guard_rx, cx.background_executor())
                .await
                .expect("acquisition should succeed");

            assert_eq!(released.load(SeqCst), 0);
            drop(guard);
            assert_eq!(released.load(SeqCst), 1);
        }

        #[gpui::test]
        async fn acquisition_error_passes_through(cx: &mut TestAppContext) {
            let (guard_tx, guard_rx) = oneshot::channel::<Result<ActivityGuard>>();
            assert!(guard_tx.send(Err(anyhow!("inhibition rejected"))).is_ok());
            assert_eq!(
                await_idle_sleep_prevention(guard_rx, cx.background_executor())
                    .await
                    .err()
                    .expect("acquisition should fail")
                    .to_string(),
                "inhibition rejected"
            );
        }

        #[gpui::test]
        async fn abandoned_acquisition_is_an_error(cx: &mut TestAppContext) {
            let (guard_tx, guard_rx) = oneshot::channel::<Result<ActivityGuard>>();
            drop(guard_tx);
            assert_eq!(
                await_idle_sleep_prevention(guard_rx, cx.background_executor())
                    .await
                    .err()
                    .expect("acquisition should fail")
                    .to_string(),
                "Idle sleep prevention request was abandoned"
            );
        }

        #[gpui::test]
        async fn late_guard_after_timeout_is_released(cx: &mut TestAppContext) {
            let released = Arc::new(AtomicUsize::new(0));
            let (guard_tx, guard_rx) = oneshot::channel();
            let task = cx.background_executor().spawn({
                let executor = cx.executor();
                async move { await_idle_sleep_prevention(guard_rx, &executor).await }
            });
            cx.run_until_parked();
            cx.advance_clock(Duration::from_secs(9));
            cx.run_until_parked();
            assert!(!guard_tx.is_canceled());
            cx.advance_clock(Duration::from_secs(1));
            assert_eq!(
                task.await
                    .err()
                    .expect("acquisition should time out")
                    .to_string(),
                "Idle sleep prevention acquisition timed out after 10 seconds"
            );

            assert!(guard_tx.is_canceled());
            if let Err(Ok(guard)) = guard_tx.send(Ok(release_guard(released.clone()))) {
                assert_eq!(released.load(SeqCst), 0);
                drop(guard);
            }
            assert_eq!(released.load(SeqCst), 1);
        }

        fn release_guard(released: Arc<AtomicUsize>) -> ActivityGuard {
            ActivityGuard::new(move || {
                released.fetch_add(1, SeqCst);
            })
        }
    }

    #[cfg(feature = "wayland")]
    mod read_fd_with_timeout {
        use super::super::{PIPE_READ_TIMEOUT, read_fd_with_limit, read_fd_with_timeout};
        use std::io::Write as _;
        use std::time::Duration;

        #[test]
        fn reads_data_written_before_close() {
            let mut pipe = filedescriptor::Pipe::new().unwrap();
            pipe.write.write_all(b"hello clipboard").unwrap();
            drop(pipe.write);

            let bytes = read_fd_with_timeout(pipe.read, PIPE_READ_TIMEOUT).unwrap();
            assert_eq!(bytes, b"hello clipboard");
        }

        #[test]
        fn more_bytes_than_the_limit_are_refused() {
            for (limit, is_read) in [(5, true), (4, false)] {
                let mut pipe = filedescriptor::Pipe::new().unwrap();
                pipe.write.write_all(b"image").unwrap();
                drop(pipe.write);
                let deadline = std::time::Instant::now() + PIPE_READ_TIMEOUT;
                let bytes = read_fd_with_limit(pipe.read, PIPE_READ_TIMEOUT, limit, deadline);
                assert_eq!(bytes.is_ok(), is_read);
            }
        }

        #[test]
        fn a_writer_that_never_ends_is_left_at_the_deadline() {
            let mut pipe = filedescriptor::Pipe::new().unwrap();
            pipe.write.write_all(b"too late").unwrap();
            drop(pipe.write);
            let deadline = std::time::Instant::now();
            let bytes = read_fd_with_limit(pipe.read, PIPE_READ_TIMEOUT, usize::MAX, deadline);
            assert!(bytes.is_err());

            let pipe = filedescriptor::Pipe::new().unwrap();
            let writer = std::thread::spawn({
                let mut write = pipe.write;
                // Writing fails once the reader has closed the pipe.
                move || {
                    while write.write_all(b"x").is_ok() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            });
            let deadline = std::time::Instant::now() + Duration::from_millis(100);
            let bytes = read_fd_with_limit(pipe.read, PIPE_READ_TIMEOUT, usize::MAX, deadline);
            assert!(bytes.is_err());
            writer.join().unwrap();
        }

        #[test]
        fn returns_empty_when_writer_closes_without_writing() {
            let pipe = filedescriptor::Pipe::new().unwrap();
            drop(pipe.write);

            let bytes = read_fd_with_timeout(pipe.read, PIPE_READ_TIMEOUT).unwrap();
            assert!(bytes.is_empty());
        }

        #[test]
        fn times_out_when_writer_never_writes() {
            let pipe = filedescriptor::Pipe::new().unwrap();
            let _open_writer = pipe.write;

            let err = read_fd_with_timeout(pipe.read, Duration::from_millis(50)).unwrap_err();
            assert!(
                err.to_string().contains("timed out"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn times_out_when_writer_stalls_after_partial_write() {
            let mut pipe = filedescriptor::Pipe::new().unwrap();
            pipe.write.write_all(b"partial").unwrap();
            let _open_writer = pipe.write;

            let err = read_fd_with_timeout(pipe.read, Duration::from_millis(50)).unwrap_err();
            assert!(
                err.to_string().contains("timed out"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn slow_writer_resets_deadline_between_chunks() {
            let pipe = filedescriptor::Pipe::new().unwrap();
            let chunks = 12;
            let gap = Duration::from_millis(40);
            let timeout = Duration::from_millis(400);

            let writer = std::thread::spawn({
                let mut write = pipe.write;
                move || {
                    for _ in 0..chunks {
                        std::thread::sleep(gap);
                        write.write_all(&[b'x'; 1000]).unwrap();
                    }
                }
            });
            // The total transfer (~480ms) exceeds the timeout; this only
            // passes because the timeout is re-armed per chunk.
            let bytes = read_fd_with_timeout(pipe.read, timeout).unwrap();
            writer.join().unwrap();
            assert_eq!(bytes, vec![b'x'; 1000 * chunks]);
        }

        #[test]
        fn refuses_a_pasted_item_that_does_not_end() {
            let mut pipe = filedescriptor::Pipe::new().unwrap();
            let writer = std::thread::spawn(move || {
                let chunk = vec![b'x'; 1024 * 1024];
                // More than any accepted item, and an end for a reader that has no limit.
                (0..300).any(|_| pipe.write.write_all(&chunk).is_err())
            });

            let result = read_fd_with_timeout(pipe.read, PIPE_READ_TIMEOUT);
            assert!(
                result.is_err(),
                "accepted {:?} bytes",
                result.map(|bytes| bytes.len())
            );
            assert!(writer.join().unwrap());
        }

        #[test]
        fn reads_payload_larger_than_pipe_capacity() {
            let pipe = filedescriptor::Pipe::new().unwrap();
            // Exceeds the 64 KiB pipe capacity, forcing the writer to block.
            let payload = vec![b'z'; 1024 * 1024];

            let writer = std::thread::spawn({
                let mut write = pipe.write;
                let payload = payload.clone();
                move || write.write_all(&payload).unwrap()
            });
            let bytes = read_fd_with_timeout(pipe.read, PIPE_READ_TIMEOUT).unwrap();
            writer.join().unwrap();
            assert_eq!(bytes, payload);
        }
    }

    #[test]
    fn clipboard_text_loses_its_byte_order_mark_and_windows_line_endings() {
        for (received, expected) in [
            ("\u{feff}https://t.me/telegram", "https://t.me/telegram"),
            ("\u{feff}\u{feff}ёж", "\u{feff}ёж"),
            ("a\u{feff}b", "a\u{feff}b"),
            ("first\r\nsecond\rthird", "first\nsecond\rthird"),
            ("", ""),
        ] {
            let plain = ClipboardItem::new_string(received.into());
            let expected = ClipboardItem::new_string(expected.into());
            assert_eq!(normalize_clipboard_text(plain.clone()), expected);
            let next_to_files = |text: ClipboardItem| {
                let files = gpui::ExternalPaths([PathBuf::from("/a.txt")].into_iter().collect());
                let mut entries = vec![gpui::ClipboardEntry::ExternalPaths(files)];
                entries.extend(text.entries);
                ClipboardItem { entries }
            };
            assert_eq!(
                normalize_clipboard_text(next_to_files(plain)),
                next_to_files(expected)
            );
            let tagged = ClipboardItem::new_string_with_json_metadata(received.into(), vec![3]);
            assert_eq!(normalize_clipboard_text(tagged.clone()), tagged);
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn file_pickers_return_local_files_only() {
        let path = |uri| file_picker_path(&ashpd::Uri::parse(uri).unwrap());
        assert_eq!(path("file:///tmp/a%20b"), Some(PathBuf::from("/tmp/a b")));
        assert_eq!(path("file:///tmp/%2500"), Some(PathBuf::from("/tmp/%00")));
        for uri in [
            "trash:///tmp/a",
            "sftp://localhost/tmp/a",
            "file://server/tmp/a",
            "file:///tmp/a%00b",
        ] {
            assert_eq!(path(uri), None, "{uri}");
        }
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn file_picker_rejects_invalid_save_paths_before_opening_the_dialog() {
        let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
        for (directory, name) in [("/tmp/a\0b", None), ("/tmp", Some("a\0b"))] {
            let mut reply = platform.prompt_for_new_path(Path::new(directory), name);
            assert!(matches!(reply.try_recv(), Ok(Some(Err(_)))));
        }
    }
}

#[cfg(all(test, feature = "wayland"))]
mod compositor_tests;

#[cfg(all(test, any(feature = "x11", feature = "wayland")))]
mod display_tests;

#[cfg(test)]
mod display_mode_tests {
    use std::{cell::Cell, process::Command};

    #[cfg(feature = "wayland")]
    use gpui::{AppContext as _, Context, IntoElement, Render, Window, WindowOptions};
    use gpui::{Application, AsyncApp, QuitMode};

    use super::*;

    /// Set in the child process that runs a scenario, naming the scenario to run.
    const SCENARIO_ENV: &str = "GPUI_LINUX_DISPLAY_MODE_SCENARIO";
    const MISSING_WAYLAND_DISPLAY: &str = "/gpui-test/wayland-display-does-not-exist";

    #[cfg(feature = "wayland")]
    #[test]
    fn failed_wayland_attach_preserves_headless_app_and_allows_retry() {
        run_scenario(
            "failed_wayland_attach_preserves_headless_app_and_allows_retry",
            WindowingModes::all(),
            |cx| {
                Box::pin(async move {
                    let entity = cx.new(|_| 1usize);
                    let (release_task, wait_for_release) = oneshot::channel();
                    let queued_task_ran = Rc::new(Cell::new(false));
                    let queued_task = cx.spawn({
                        let queued_task_ran = queued_task_ran.clone();
                        async move |_| {
                            wait_for_release
                                .await
                                .expect("queued task release sender remains alive");
                            queued_task_ran.set(true);
                        }
                    });

                    let first_attach = cx.update(|cx| {
                        cx.request_windowing(WindowingRequest::Windowed(
                            GraphicalEnvironment::detect(),
                        ))
                    });
                    assert_error_contains(
                        first_attach.await,
                        "failed to connect to Wayland compositor",
                    );
                    entity.update(cx, |value, _| *value += 1);
                    release_task
                        .send(())
                        .expect("queued task remains attached to the executor");
                    queued_task.await;
                    assert!(queued_task_ran.get());

                    let second_attach = cx.update(|cx| {
                        cx.request_windowing(WindowingRequest::Windowed(
                            GraphicalEnvironment::detect(),
                        ))
                    });
                    assert_error_contains(
                        second_attach.await,
                        "failed to connect to Wayland compositor",
                    );
                    entity.update(cx, |value, _| *value += 1);
                    assert_eq!(entity.read_with(cx, |value, _| *value), 3);
                })
            },
        );
    }

    #[cfg(feature = "wayland")]
    #[test]
    fn headless_windows_block_switching_to_a_display_server() {
        run_scenario(
            "headless_windows_block_switching_to_a_display_server",
            WindowingModes::all(),
            |cx| {
                Box::pin(async move {
                    let window = cx
                        .update(|cx| {
                            cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Blank))
                        })
                        .await
                        .expect("headless mode opens headless windows");
                    let attach = cx.update(|cx| {
                        cx.request_windowing(WindowingRequest::Windowed(
                            GraphicalEnvironment::detect(),
                        ))
                    });
                    assert_error_contains(attach.await, "while windows are open");

                    cx.update(|cx| window.update(cx, |_, window, _| window.remove_window()))
                        .expect("close the headless window");
                    let attach = cx.update(|cx| {
                        cx.request_windowing(WindowingRequest::Windowed(
                            GraphicalEnvironment::detect(),
                        ))
                    });
                    assert_error_contains(attach.await, "failed to connect to Wayland compositor");
                })
            },
        );
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn keystrokes_keep_text_with_multiple_codepoints() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_string(
            &context,
            r#"xkb_keymap {
                xkb_keycodes "test" { <AD08> = 31; <RTRN> = 36; <DELE> = 119; };
                xkb_types "test" { };
                xkb_compat "test" { };
                xkb_symbols "test" {
                    key <AD08> { [ { i, j } ] };
                    key <RTRN> { [ Return ] };
                    key <DELE> { [ Delete ] };
                };
            };"#
            .into(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            xkb::COMPILE_NO_FLAGS,
        )
        .expect("the keymap should compile");
        let mut state = State::new(&keymap);

        for (name, expected) in [("AD08", Some("ij")), ("RTRN", None), ("DELE", None)] {
            let code = keymap.key_by_name(name).expect("the keymap has the key");
            state.update_key(code, xkb::KeyDirection::Down);
            let keystroke = keystroke_from_xkb(&state, modifiers_from_xkb(&state), code);
            assert_eq!(keystroke.key_char.as_deref(), expected, "{name}");
            state.update_key(code, xkb::KeyDirection::Up);
        }
    }

    #[test]
    fn display_modes_limit_switching() {
        run_scenario(
            "display_modes_limit_switching",
            WindowingModes::HEADLESS,
            |cx| {
                Box::pin(async move {
                    let attach = cx.update(|cx| {
                        cx.request_windowing(WindowingRequest::Windowed(
                            GraphicalEnvironment::detect(),
                        ))
                    });
                    assert_error_contains(attach.await, "names no display server that");
                    assert_eq!(cx.update(|cx| cx.compositor_name()), "headless");
                    assert!(cx.update(|cx| cx.graphical_environment()).is_none());

                    let detach = cx.update(|cx| cx.request_windowing(WindowingRequest::Headless));
                    assert_error_contains(detach.await, "already headless");
                })
            },
        );
    }

    #[test]
    fn dropping_platform_does_not_invoke_callbacks() {
        let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
        let keyboard_calls = Rc::new(Cell::new(0usize));
        let display_calls = Rc::new(Cell::new(0usize));
        platform.on_keyboard_layout_change(Box::new({
            let keyboard_calls = keyboard_calls.clone();
            move || keyboard_calls.set(keyboard_calls.get() + 1)
        }));
        platform.on_displays_changed(Box::new({
            let display_calls = display_calls.clone();
            move || display_calls.set(display_calls.get() + 1)
        }));

        drop(platform);

        assert_eq!((keyboard_calls.get(), display_calls.get()), (0, 0));
    }

    #[test]
    fn apply_pending_mode_clears_state_before_callbacks() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        let keyboard_saw_cleared = Rc::new(Cell::new(false));
        let displays_saw_cleared = Rc::new(Cell::new(false));
        let keyboard_reentrant = Rc::new(RefCell::new(None));
        let displays_reentrant = Rc::new(RefCell::new(None));

        platform.on_keyboard_layout_change(Box::new({
            let platform = Rc::downgrade(&platform);
            let keyboard_saw_cleared = keyboard_saw_cleared.clone();
            let keyboard_reentrant = keyboard_reentrant.clone();
            move || {
                let Some(platform) = platform.upgrade() else {
                    return;
                };
                keyboard_saw_cleared.set(
                    platform.pending_mode.borrow().is_none()
                        && platform.transition_waiter.borrow().is_none(),
                );
                let result = futures::FutureExt::now_or_never(
                    platform.request_windowing(WindowingRequest::Headless),
                )
                .expect("headless-to-headless rejection is immediately ready");
                *keyboard_reentrant.borrow_mut() = Some(result);
            }
        }));

        platform.on_displays_changed(Box::new({
            let platform = Rc::downgrade(&platform);
            let displays_saw_cleared = displays_saw_cleared.clone();
            let displays_reentrant = displays_reentrant.clone();
            move || {
                let Some(platform) = platform.upgrade() else {
                    return;
                };
                displays_saw_cleared.set(
                    platform.pending_mode.borrow().is_none()
                        && platform.transition_waiter.borrow().is_none(),
                );
                let result = futures::FutureExt::now_or_never(
                    platform.request_windowing(WindowingRequest::Headless),
                )
                .expect("headless-to-headless rejection is immediately ready");
                *displays_reentrant.borrow_mut() = Some(result);
            }
        }));

        let (sender, mut receiver) = oneshot::channel();
        *platform.pending_mode.borrow_mut() = Some(WindowingRequest::Headless);
        *platform.transition_waiter.borrow_mut() = Some(sender);

        platform.apply_pending_mode();

        assert!(keyboard_saw_cleared.get());
        assert!(displays_saw_cleared.get());
        assert_error_contains(
            keyboard_reentrant
                .borrow_mut()
                .take()
                .expect("keyboard_layout_change callback ran"),
            "already headless",
        );
        assert_error_contains(
            displays_reentrant
                .borrow_mut()
                .take()
                .expect("displays_changed callback ran"),
            "already headless",
        );
        assert!(
            receiver
                .try_recv()
                .expect("transition waiter was not canceled")
                .expect("transition waiter received a result")
                .is_ok()
        );
        assert!(platform.pending_mode.borrow().is_none());
        assert!(platform.transition_waiter.borrow().is_none());
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn displays_changed_callback_can_queue_next_mode_transition() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::all()));
        let queued_task: Rc<RefCell<Option<Task<anyhow::Result<()>>>>> =
            Rc::new(RefCell::new(None));

        platform.on_displays_changed(Box::new({
            let platform = Rc::downgrade(&platform);
            let queued_task = queued_task.clone();
            move || {
                let Some(platform) = platform.upgrade() else {
                    return;
                };
                let environment = GraphicalEnvironment {
                    wayland_display: Some(MISSING_WAYLAND_DISPLAY.into()),
                    x11_display: Some(":99".into()),
                    ..GraphicalEnvironment::default()
                };
                let mut task = platform.request_windowing(WindowingRequest::Windowed(environment));
                assert!(
                    futures::FutureExt::now_or_never(&mut task).is_none(),
                    "follow-up mode switch should queue instead of failing as already in progress"
                );
                *queued_task.borrow_mut() = Some(task);
            }
        }));

        let (sender, mut receiver) = oneshot::channel();
        *platform.pending_mode.borrow_mut() = Some(WindowingRequest::Headless);
        *platform.transition_waiter.borrow_mut() = Some(sender);

        platform.apply_pending_mode();

        assert!(queued_task.borrow().is_some());
        assert!(
            receiver
                .try_recv()
                .expect("first transition waiter was not canceled")
                .expect("first transition waiter received a result")
                .is_ok()
        );
        assert!(platform.pending_mode.borrow().is_some());
        assert!(platform.transition_waiter.borrow().is_some());
        drop(queued_task.borrow_mut().take());
    }

    #[test]
    fn panicking_mode_change_callback_clears_pending_mode() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        platform.on_displays_changed(Box::new(|| {
            panic!("simulated displays_changed panic");
        }));

        let (sender, mut receiver) = oneshot::channel();
        *platform.pending_mode.borrow_mut() = Some(WindowingRequest::Headless);
        *platform.transition_waiter.borrow_mut() = Some(sender);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            platform.apply_pending_mode();
        }));
        assert!(result.is_err());
        assert!(platform.pending_mode.borrow().is_none());
        assert!(platform.transition_waiter.borrow().is_none());
        assert!(receiver.try_recv().is_err());

        let follow_up = futures::FutureExt::now_or_never(
            platform.request_windowing(WindowingRequest::Headless),
        )
        .expect("headless-to-headless rejection is immediately ready");
        assert_error_contains(follow_up, "already headless");
    }

    #[test]
    fn resizing_a_headless_window_updates_its_viewport() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        platform.set_initial_windowing(WindowingRequest::Headless);
        run_app(platform, |cx| {
            Box::pin(async move {
                use gpui::{AppContext as _, WindowOptions};

                let window = cx
                    .update(|cx| {
                        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| gpui::Empty))
                    })
                    .await
                    .expect("open a headless window");
                let size = gpui::size(gpui::px(640.), gpui::px(480.));
                cx.update(|cx| window.update(cx, |_, window, _| window.resize(size)))
                    .expect("resize the headless window");
                // The platform reports the new size in an earlier task than this one.
                cx.spawn(async |_| {}).await;
                cx.update(|cx| {
                    window.update(cx, |_, window, _| {
                        assert_eq!(window.bounds().size, size);
                        assert_eq!(window.viewport_size(), size);
                    })
                })
                .expect("read the headless window");
            })
        });
    }

    #[test]
    fn fullscreen_headless_window_preserves_bounds_after_open() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        platform.set_initial_windowing(WindowingRequest::Headless);
        run_app(platform, |cx| {
            Box::pin(async move {
                use gpui::{AppContext as _, WindowBounds, WindowOptions};

                let bounds = gpui::Bounds::default();
                let window = cx
                    .update(|cx| {
                        cx.open_window(
                            WindowOptions {
                                window_bounds: Some(WindowBounds::Fullscreen(bounds)),
                                ..WindowOptions::default()
                            },
                            |_, cx| cx.new(|_| gpui::Empty),
                        )
                    })
                    .await
                    .expect("open a fullscreen headless window");

                cx.update(|cx| {
                    window.update(cx, |_, window, _| {
                        assert!(window.is_fullscreen());
                        assert_eq!(window.window_bounds(), WindowBounds::Fullscreen(bounds));

                        window.toggle_fullscreen();
                        assert!(!window.is_fullscreen());
                        assert_eq!(window.window_bounds(), WindowBounds::Windowed(bounds));

                        window.toggle_fullscreen();
                        assert!(window.is_fullscreen());
                        assert_eq!(window.window_bounds(), WindowBounds::Fullscreen(bounds));
                    })
                })
                .expect("inspect fullscreen headless window");
            })
        });
    }

    #[cfg(all(feature = "wayland", feature = "x11"))]
    #[test]
    fn switching_from_headless_to_windowed_falls_back_to_x11() {
        const MISSING_X11_DISPLAY: &str = "gpui-nonexistent-x11-display:999999";
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::all()));
        let environment = GraphicalEnvironment {
            wayland_display: Some(MISSING_WAYLAND_DISPLAY.into()),
            x11_display: Some(MISSING_X11_DISPLAY.into()),
            ..GraphicalEnvironment::default()
        };
        let (sender, mut receiver) = oneshot::channel();
        *platform.pending_mode.borrow_mut() = Some(WindowingRequest::Windowed(environment));
        *platform.transition_waiter.borrow_mut() = Some(sender);

        platform.apply_pending_mode();

        let error = receiver
            .try_recv()
            .expect("transition waiter was not canceled")
            .expect("transition waiter received a result")
            .expect_err("neither display server exists");
        let error = format!("{error:#}");
        assert!(
            error.contains("failed to connect to Wayland compositor"),
            "{error}"
        );
        assert!(error.contains("failed to connect to X server"), "{error}");
        assert_eq!(platform.compositor_name(), "headless");
    }

    #[cfg(feature = "wayland")]
    struct Blank;

    #[cfg(feature = "wayland")]
    impl Render for Blank {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            gpui::Empty
        }
    }

    type Scenario = fn(&mut AsyncApp) -> futures::future::LocalBoxFuture<'_, ()>;

    pub(super) fn run_app(platform: Rc<LinuxPlatform>, scenario: Scenario) {
        let completed = Rc::new(Cell::new(false));
        Application::with_platform(platform)
            .with_quit_mode(QuitMode::Explicit)
            .run({
                let completed = completed.clone();
                move |cx| {
                    cx.spawn(async move |cx| {
                        scenario(cx).await;
                        completed.set(true);
                        cx.update(|cx| cx.quit());
                    })
                    .detach();
                }
            });
        assert!(completed.get(), "scenario did not complete");
    }

    #[cfg(all(feature = "wayland", feature = "x11"))]
    #[test]
    fn a_wayland_display_without_a_compositor_leaves_the_x_server_to_the_app() {
        const MISSING_X11_DISPLAY: &str = "gpui-nonexistent-x11-display:999999";
        let connect = |modes, wayland: Option<&str>| {
            let platform = LinuxPlatform::new(modes);
            platform.startup_environment.borrow_mut().take();
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                platform.connect_initially_with(|| GraphicalEnvironment {
                    wayland_display: wayland.map(Into::into),
                    x11_display: Some(MISSING_X11_DISPLAY.into()),
                    ..GraphicalEnvironment::default()
                });
            }))
            .expect_err("neither display server exists");
            panic.downcast_ref::<String>().cloned().unwrap_or_default()
        };

        let both = connect(WindowingModes::all(), Some(MISSING_WAYLAND_DISPLAY));
        assert!(
            both.contains("failed to connect to Wayland compositor"),
            "{both}"
        );
        assert!(both.contains("failed to connect to X server"), "{both}");

        let only_wayland = connect(WindowingModes::WAYLAND, Some(MISSING_WAYLAND_DISPLAY));
        assert!(!only_wayland.contains("X server"), "{only_wayland}");
        let only_x11 = connect(WindowingModes::all(), None);
        assert!(!only_x11.contains("Wayland"), "{only_x11}");
    }

    #[cfg(feature = "wayland")]
    #[test]
    fn inherited_wayland_socket_connects_without_wayland_display() {
        use std::{io::Read as _, net::Shutdown, os::unix::net::UnixStream};

        const MISSING_X11_DISPLAY: &str = "gpui-nonexistent-x11-display:999999";

        let run_connect =
            |modes, explicit_request: Option<WindowingRequest>, detected: GraphicalEnvironment| {
                let (client, mut server) = UnixStream::pair().expect("socket pair");
                server
                    .shutdown(Shutdown::Write)
                    .expect("half-close server end");
                let platform = LinuxPlatform::new(modes);
                if let Some(request) = explicit_request {
                    platform.set_initial_windowing(request);
                }
                platform
                    .startup_environment
                    .borrow_mut()
                    .get_or_insert_default()
                    .wayland_socket = Some(client);

                let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    platform.connect_initially_with(|| detected);
                }))
                .err()
                .map(|payload| {
                    payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                        .unwrap_or_default()
                });

                let mut received = Vec::new();
                server
                    .read_to_end(&mut received)
                    .expect("read Wayland handshake from socket");
                (platform.compositor_name(), panic, received)
            };

        for (modes, detected) in [
            (WindowingModes::all(), GraphicalEnvironment::default()),
            (WindowingModes::WAYLAND, GraphicalEnvironment::default()),
            (
                WindowingModes::all(),
                GraphicalEnvironment {
                    x11_display: Some(MISSING_X11_DISPLAY.into()),
                    ..GraphicalEnvironment::default()
                },
            ),
        ] {
            let (_, panic, received) = run_connect(modes, None, detected);
            let message = panic.expect("Wayland connection should be attempted on the socket");
            assert!(
                message.contains("failed to initialize Wayland registry"),
                "expected Wayland handshake on inherited socket, got: {message}"
            );
            assert!(
                !received.is_empty(),
                "Wayland handshake bytes should be written to the inherited socket"
            );
        }

        #[cfg(feature = "x11")]
        {
            let (_, panic, received) = run_connect(
                WindowingModes::all(),
                Some(WindowingRequest::Windowed(GraphicalEnvironment {
                    x11_display: Some(MISSING_X11_DISPLAY.into()),
                    ..GraphicalEnvironment::default()
                })),
                GraphicalEnvironment::default(),
            );
            let message = panic.expect("explicit X11 request should attempt X11 connection");
            assert!(
                message.contains("failed to connect to X server"),
                "expected X11 connection attempt, got: {message}"
            );
            assert!(
                received.is_empty(),
                "inherited WAYLAND_SOCKET must not be used for an explicit X11 request"
            );
        }

        {
            let (_, panic, received) = run_connect(
                WindowingModes::all(),
                Some(WindowingRequest::Windowed(GraphicalEnvironment {
                    wayland_display: Some(MISSING_WAYLAND_DISPLAY.into()),
                    ..GraphicalEnvironment::default()
                })),
                GraphicalEnvironment::default(),
            );
            let message = panic.expect("explicit Wayland request should connect to its display");
            assert!(
                message.contains("failed to connect to Wayland compositor"),
                "expected explicit WAYLAND_DISPLAY connection attempt, got: {message}"
            );
            assert!(
                received.is_empty(),
                "inherited WAYLAND_SOCKET must not be used for an explicit Wayland request"
            );
        }

        for (modes, explicit_request) in [
            (WindowingModes::all(), Some(WindowingRequest::Headless)),
            (
                WindowingModes::all(),
                Some(WindowingRequest::Windowed(GraphicalEnvironment::default())),
            ),
            (WindowingModes::HEADLESS, None),
        ] {
            let (compositor, panic, received) =
                run_connect(modes, explicit_request, GraphicalEnvironment::default());
            assert!(panic.is_none(), "unexpected panic: {panic:?}");
            assert_eq!(compositor, "headless");
            assert!(received.is_empty());
        }
    }

    /// Runs `scenario` on a headless platform in a child process, where `WAYLAND_DISPLAY` names a
    /// socket that doesn't exist.
    fn run_scenario(name: &str, modes: WindowingModes, scenario: Scenario) {
        if std::env::var(SCENARIO_ENV).as_deref() == Ok(name) {
            let platform = Rc::new(LinuxPlatform::new(modes));
            platform.set_initial_windowing(WindowingRequest::Headless);
            run_app(platform, scenario);
            return;
        }

        // Test names don't include the crate's name.
        let module = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, module)| module);
        let test_name = format!("{module}::{name}");
        #[allow(
            clippy::disallowed_methods,
            reason = "the test thread has nothing else to do while the child runs"
        )]
        let output = Command::new(std::env::current_exe().expect("current test executable"))
            .args(["--exact", &test_name, "--nocapture"])
            .env(SCENARIO_ENV, name)
            .env("WAYLAND_DISPLAY", MISSING_WAYLAND_DISPLAY)
            .env_remove("DISPLAY")
            .output()
            .expect("run the scenario in a child process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "scenario failed\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn currency_and_greek_dead_keys_show_their_spacing_symbol() {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let table = xkb::compose::Table::new_from_locale(
            &context,
            std::ffi::OsStr::new("en_US.UTF-8"),
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .unwrap();
        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        for (dead, key, result) in [
            (Keysym::dead_currency, Keysym::e, "€"),
            (Keysym::dead_greek, Keysym::a, "α"),
        ] {
            compose.reset();
            compose.feed(dead);
            let preedit = compose
                .utf8()
                .or_else(|| keystroke_underlying_dead_key(dead));
            compose.feed(Keysym::space);
            let symbol = compose.utf8().unwrap();
            assert_eq!(preedit.as_deref(), Some(symbol.as_str()), "{dead:?}");
            compose.reset();
            compose.feed(dead);
            compose.feed(key);
            assert_eq!(compose.utf8().as_deref(), Some(result));
        }
    }

    fn assert_error_contains(result: anyhow::Result<()>, expected: &str) {
        let error = result.expect_err("the transition fails");
        assert!(
            format!("{error:#}").contains(expected),
            "expected an error containing {expected:?}, got: {error:#}"
        );
    }

    #[cfg(any(feature = "wayland", feature = "x11"))]
    #[test]
    fn file_picker_response_cancellation_is_distinct_from_failure() {
        let cancelled = ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled);
        let failure = ashpd::Error::Response(ashpd::desktop::ResponseError::Other);
        assert!(file_picker_response_was_cancelled(&cancelled));
        assert!(!file_picker_response_was_cancelled(&failure));
    }
}

#[cfg(all(test, any(feature = "wayland", feature = "x11")))]
pub(super) fn pictured_files() -> gpui::ExternalDragPayload {
    use gpui::{Bounds, DragPicture, FileDragPaths, ImageFrame, RenderImage, point, px, size};
    let frame = ImageFrame::from_bgra(1, 1, vec![30, 80, 220, 255], Default::default()).unwrap();
    let picture = DragPicture {
        image: RenderImage::from_frames([frame]).into(),
        bounds: Bounds::new(point(px(-12.), px(-9.)), size(px(48.), px(30.))).to_device_pixels(1.),
    };
    gpui::ExternalDragPayload::Files(
        FileDragPaths::new([("/tmp/photo".into(), false), ("/tmp/second".into(), false)])
            .with_picture(picture),
    )
}
