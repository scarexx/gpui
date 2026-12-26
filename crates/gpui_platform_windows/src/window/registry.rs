use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use gpui::{FrameRequestSource, PlatformDisplay, PlatformFrameSignal};
use gpui_util::ResultExt;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;
use windows::Win32::{
    Foundation::{HWND, LPARAM, WPARAM},
    Graphics::Gdi::{RDW_INVALIDATE, RedrawWindow},
    System::Threading::GetCurrentThreadId,
    UI::{
        Input::KeyboardAndMouse::{GetActiveWindow, IsWindowEnabled},
        WindowsAndMessaging::{
            EnumThreadWindows, EnumWindows, GW_OWNER, GetWindow, IsIconic, IsWindowVisible,
            PostMessageW,
        },
    },
};

use crate::messages::WM_GPUI_PRESENTABILITY_CHANGED;
use crate::vsync_worker::VsyncWorker;
use crate::window::{
    WindowsWindowInner, cover::CoverLimit, is_cloaked, is_shown_and_not_minimized,
    is_window_presentable,
};
use crate::wrapper::SafeHwnd;

/// Keeps UI and vsync entries in registration order. Only the UI thread
/// can resolve a registered HWND to its Rust window.
pub(crate) struct WindowRegistry {
    windows: RefCell<SmallVec<[(HWND, Weak<WindowsWindowInner>); 4]>>,
    vsync: Arc<VsyncWindows>,
}

impl WindowRegistry {
    pub(crate) fn new(validation_number: usize, refresh_dirty: Arc<AtomicBool>) -> Rc<Self> {
        Rc::new(Self {
            windows: RefCell::default(),
            vsync: Arc::new(VsyncWindows {
                windows: RwLock::default(),
                display_on: AtomicBool::new(true),
                session_locked: AtomicBool::new(false),
                validation_number,
                refresh_dirty,
            }),
        })
    }

    pub(super) fn register(&self, window: &Rc<WindowsWindowInner>) -> anyhow::Result<()> {
        // Native placement can deliver WM_DESTROY before the window is registered.
        anyhow::ensure!(!window.destroyed.get(), "window destroyed during creation");
        let hwnd = window.hwnd;
        let mut windows = self.windows.borrow_mut();
        let mut vsync = self.vsync.windows.write();
        debug_assert_eq!(windows.len(), vsync.len());
        debug_assert!(!windows.iter().any(|(handle, _)| *handle == hwnd));
        windows.push((hwnd, Rc::downgrade(window)));
        vsync.push(VsyncWindow {
            handle: hwnd.into(),
            frame_signal: window.state.frame_signal.clone(),
            frame_requested: window.state.frame_requested.clone(),
            cover_limit: Mutex::default(),
            presentable: AtomicBool::new(false),
            refresh_interval_nanos: AtomicU64::new(refresh_interval_nanos(
                window.state.display.get().refresh_interval(),
            )),
        });
        Ok(())
    }

    pub(super) fn remove(&self, hwnd: HWND) {
        let mut windows = self.windows.borrow_mut();
        let Some(index) = windows.iter().position(|(handle, _)| *handle == hwnd) else {
            return;
        };
        let mut vsync = self.vsync.windows.write();
        debug_assert_eq!(windows.len(), vsync.len());
        debug_assert_eq!(vsync[index].handle.as_raw(), hwnd);
        windows.remove(index);
        if vsync.remove(index).presentable.into_inner() {
            self.vsync.refresh_dirty.store(true, Ordering::Release);
        }
    }

    pub(crate) fn get(&self, hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
        self.windows
            .borrow()
            .iter()
            .find(|(handle, _)| *handle == hwnd)
            .and_then(|(_, window)| window.upgrade())
    }

    /// Whether an open modal dialog still needs `owner` to stay disabled.
    pub(super) fn has_modal_dialog(&self, owner: HWND) -> bool {
        self.windows
            .borrow()
            .iter()
            .filter_map(|(_, window)| window.upgrade())
            .any(|window| window.modal_owner == Some(owner))
    }

    /// The dialog that blocks `owner`, directly or through other dialogs, and takes input. The
    /// last ones can be native. They run on their own threads, and GPUI doesn't know their windows.
    pub(super) fn blocking_dialog(&self, owner: HWND) -> Option<HWND> {
        // SAFETY: IsIconic queries the HWND without retaining it.
        let is_minimized = unsafe { IsIconic(owner) }.as_bool();
        windows_from_top(None)?.into_iter().find(|hwnd| {
            let mut window = *hwnd;
            // SAFETY: These calls only query windows, and accept handles that are no longer valid.
            unsafe {
                // Windows hides the dialogs of a minimized window. Others were never shown.
                if !IsWindowEnabled(window).as_bool()
                    || !(is_minimized || IsWindowVisible(window).as_bool())
                {
                    return false;
                }
                while self.get(window).is_none() {
                    window = match GetWindow(window, GW_OWNER) {
                        // Dialogs disable their owners. Tooltips don't.
                        Ok(owner) if !IsWindowEnabled(owner).as_bool() => owner,
                        _ => return false,
                    };
                }
            }
            self.leads_to(window, owner)
        })
    }

    /// Whether the window is `owner` or a modal dialog on it, directly or through other dialogs.
    fn leads_to(&self, window: HWND, owner: HWND) -> bool {
        let mut next = Some(window);
        while let Some(hwnd) = next {
            if hwnd == owner {
                return true;
            }
            next = self.get(hwnd).and_then(|window| window.modal_owner);
        }
        false
    }

    /// Keep owned windows and minimized windows in native Z order. Unlike
    /// minimization, hiding clears WS_VISIBLE and takes a window out of the stack.
    pub(crate) fn window_stack(&self) -> Option<impl Iterator<Item = Rc<WindowsWindowInner>>> {
        // SAFETY: GetCurrentThreadId has no preconditions.
        let windows = windows_from_top(Some(unsafe { GetCurrentThreadId() }))?;
        Some(windows.into_iter().filter_map(|hwnd| {
            let window = self.get(hwnd)?;
            // SAFETY: IsWindowVisible queries the HWND without retaining it.
            let visible = unsafe { IsWindowVisible(hwnd) }.as_bool();
            (visible && !window.destroyed.get()).then_some(window)
        }))
    }

    /// The window that a new dialog blocks and closes with. That is the active
    /// window, or the one behind it if the active window is a pop-up or closing,
    /// because the dialog has to outlive those.
    pub(crate) fn dialog_owner(&self) -> Option<Rc<WindowsWindowInner>> {
        // SAFETY: GetActiveWindow only queries the calling UI thread.
        let active = unsafe { GetActiveWindow() };
        if active.is_invalid() {
            return None;
        }
        if let Some(window) = self.get(active)
            && !window.is_popup()
        {
            return Some(window);
        }
        // A window that another dialog disabled will do. The new dialog disables it as well.
        self.window_stack()?.find(|window| {
            window.is_registered() && !window.is_popup() && is_window_presentable(window.hwnd)
        })
    }

    /// The window for [`WindowsWindowInner::activate`]. A dialog can block it.
    pub(crate) fn activation_target(
        &self,
        active: Option<Rc<WindowsWindowInner>>,
    ) -> Option<Rc<WindowsWindowInner>> {
        if let Some(window) = &active
            && window.can_activate()
        {
            return active;
        }

        let candidates = self
            .window_stack()?
            .filter(|window| window.focus_target().is_some());
        let mut frontmost = None;
        let mut popup = None;
        for candidate in candidates {
            if let Some(active) = &active
                && self.leads_to(candidate.hwnd, active.hwnd)
            {
                return Some(candidate);
            }
            if candidate.is_popup() {
                popup.get_or_insert(candidate);
            } else if active.is_none() {
                return Some(candidate);
            } else {
                frontmost.get_or_insert(candidate);
            }
        }
        frontmost.or(popup)
    }

    #[cfg(any(feature = "d3d11", test))]
    pub(crate) fn for_each_live_window(&self, mut visit: impl FnMut(HWND)) {
        self.for_each_live_inner(|window| visit(window.hwnd));
    }

    /// Dispatch can re-enter teardown. Release the borrow before the first
    /// callback and skip HWNDs destroyed and possibly reused since the snapshot.
    pub(crate) fn for_each_live_inner(&self, mut visit: impl FnMut(&WindowsWindowInner)) {
        let windows: SmallVec<[_; 4]> = self
            .windows
            .borrow()
            .iter()
            .filter_map(|(_, window)| window.upgrade())
            .collect();
        for window in windows {
            if !window.destroyed.get() {
                visit(&window);
            }
        }
    }

    /// Whether the display of this session is on and shows more than the lock screen. Until
    /// Windows reports otherwise, it does.
    pub(crate) fn display_shows_windows(&self) -> bool {
        self.vsync.display_shows_windows()
    }

    pub(crate) fn set_session_locked(&self, locked: bool) {
        self.vsync.session_locked.store(locked, Ordering::Release);
    }

    pub(crate) fn set_display_on(&self, on: bool) {
        self.vsync.display_on.store(on, Ordering::Release);
    }

    /// Lets the window draw at once again. Returns whether it seemed to be covered.
    pub(super) fn uncover(&self, hwnd: HWND) -> bool {
        self.vsync
            .windows
            .read()
            .iter()
            .find(|window| window.handle.as_raw() == hwnd)
            .is_some_and(|window| window.cover_limit.lock().uncover())
    }

    pub(crate) fn vsync_windows(&self) -> std::sync::Weak<VsyncWindows> {
        Arc::downgrade(&self.vsync)
    }

    pub(super) fn set_refresh_interval(&self, hwnd: HWND, interval: Option<Duration>) {
        if let Some(window) = self
            .vsync
            .windows
            .read()
            .iter()
            .find(|window| window.handle.as_raw() == hwnd)
        {
            window
                .refresh_interval_nanos
                .store(refresh_interval_nanos(interval), Ordering::Release);
        }
    }
}

/// The top-level windows of a thread, or of the whole desktop, in Z order.
fn windows_from_top(thread: Option<u32>) -> Option<Vec<HWND>> {
    unsafe extern "system" fn collect(hwnd: HWND, data: LPARAM) -> windows::core::BOOL {
        // SAFETY: Windows calls us synchronously with exclusive access to the vector.
        unsafe { &mut *(data.0 as *mut Vec<HWND>) }.push(hwnd);
        true.into()
    }

    let mut windows = Vec::new();
    let data = LPARAM(std::ptr::from_mut(&mut windows) as isize);
    // SAFETY: The vector lives through the final callback and is not otherwise accessed.
    let complete = unsafe {
        match thread {
            Some(thread) => EnumThreadWindows(thread, Some(collect), data).as_bool(),
            None => EnumWindows(Some(collect), data).is_ok(),
        }
    };
    complete.then_some(windows)
}

/// The vsync thread holds a read lock while using HWNDs. Removing a window
/// waits for that use to finish before the UI thread can destroy the HWND.
pub(crate) struct VsyncWindows {
    windows: RwLock<SmallVec<[VsyncWindow; 4]>>,
    display_on: AtomicBool,
    session_locked: AtomicBool,
    validation_number: usize,
    refresh_dirty: Arc<AtomicBool>,
}

struct VsyncWindow {
    handle: SafeHwnd,
    frame_signal: Arc<PlatformFrameSignal>,
    frame_requested: Arc<AtomicBool>,
    cover_limit: Mutex<CoverLimit>,
    presentable: AtomicBool,
    refresh_interval_nanos: AtomicU64,
}

fn refresh_interval_nanos(interval: Option<Duration>) -> u64 {
    interval
        .map(|interval| interval.as_nanos().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

impl VsyncWindows {
    #[cfg(test)]
    pub(crate) fn contains(&self, hwnd: HWND) -> bool {
        self.windows
            .read()
            .iter()
            .any(|window| window.handle.as_raw() == hwnd)
    }

    /// Invalidate each presentable window that requested a frame or just
    /// became presentable. Return whether any window needs the compositor
    /// clock: an invalidated window may request another frame. A visible,
    /// cloaked window (for example on another virtual desktop) can uncloak
    /// without a window message, and the frame of a covered window can wait;
    /// both use the idle cover-check cadence instead of running vsync while
    /// hidden.
    pub(crate) fn request_frames(
        &self,
        worker: &VsyncWorker,
        signal_at: Option<gpui_scheduler::Instant>,
        signal_source: FrameRequestSource,
    ) -> bool {
        self.request_frames_with(worker, signal_at, signal_source, |hwnd| {
            // SAFETY: The HWND remains registered and invalidation does not force synchronous paint.
            unsafe { RedrawWindow(Some(hwnd), None, None, RDW_INVALIDATE) }.ok()
        })
    }

    fn display_shows_windows(&self) -> bool {
        self.display_on.load(Ordering::Acquire) && !self.session_locked.load(Ordering::Acquire)
    }

    pub(super) fn request_frames_with(
        &self,
        worker: &VsyncWorker,
        signal_at: Option<gpui_scheduler::Instant>,
        signal_source: FrameRequestSource,
        mut invalidate: impl FnMut(HWND) -> windows_core::Result<()>,
    ) -> bool {
        let windows = self.windows.read();
        // A new graphics session may have registered windows while we waited.
        if worker.is_stopped() {
            return false;
        }
        let now = signal_at.unwrap_or_else(gpui_scheduler::Instant::now);
        let mut needs_vsync = false;
        let mut frame_waits = false;
        // The compositor keeps its pace while the display is off or locked, so nothing
        // else would stop the frames that no one can see.
        let display_shows_windows = self.display_shows_windows();
        for window in windows.iter() {
            let hwnd = window.handle.as_raw();
            let shown = display_shows_windows && is_shown_and_not_minimized(hwnd);
            let presentable = shown && !is_cloaked(hwnd);
            let was_presentable = window.presentable.swap(presentable, Ordering::Relaxed);
            if was_presentable != presentable {
                // The fastest visible display can change without a monitor change.
                self.refresh_dirty.store(true, Ordering::Release);
                // SAFETY: The read lock keeps the HWND registered. The message carries no pointers.
                unsafe {
                    PostMessageW(
                        Some(hwnd),
                        WM_GPUI_PRESENTABILITY_CHANGED,
                        WPARAM(self.validation_number),
                        LPARAM(0),
                    )
                }
                .log_err();
            }
            if !presentable {
                frame_waits |= shown;
                window.frame_signal.take();
                continue;
            }
            // Requests made while the window couldn't be presented are kept
            // until now. A window that just became presentable gets a frame
            // either way.
            if was_presentable {
                if !window.frame_requested.load(Ordering::Acquire) {
                    continue;
                }
                if window.cover_limit.lock().delays_frame(hwnd, now) {
                    frame_waits = true;
                    continue;
                }
            }
            window.frame_requested.store(false, Ordering::Release);
            window.cover_limit.lock().frame_requested(now);
            needs_vsync = true;
            if let Some(signal_at) = signal_at {
                window.frame_signal.record(signal_at, signal_source);
            }
            if invalidate(hwnd).log_err().is_none() {
                window.frame_requested.store(true, Ordering::Release);
            }
        }
        worker.set_frame_waits(frame_waits);
        needs_vsync
    }

    /// Shortest refresh among presentable windows. A mixed 60 Hz and 120 Hz
    /// desktop paces at the faster display so the 120 Hz window is not capped.
    pub(crate) fn fastest_presentable_refresh_interval(&self) -> Option<Duration> {
        let windows = self.windows.read();
        let mut fastest = None;
        for window in windows.iter() {
            let hwnd = window.handle.as_raw();
            if !is_shown_and_not_minimized(hwnd) || is_cloaked(hwnd) {
                continue;
            }
            let nanos = window.refresh_interval_nanos.load(Ordering::Acquire);
            if nanos == 0 {
                continue;
            }
            let interval = Duration::from_nanos(nanos);
            fastest = Some(fastest.map_or(interval, |current: Duration| current.min(interval)));
        }
        fastest
    }
}
