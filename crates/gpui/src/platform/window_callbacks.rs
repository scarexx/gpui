use crate::{
    DispatchEventResult, ForegroundExecutor, KeyDownEvent, NativeViewId, Pixels, PlatformInput,
    PlatformInputHandler, Point, RequestFrameOptions, Size, WindowControlArea, WindowInsets,
    WindowVisibility,
};
use std::{cell::Cell, rc::Rc};

/// Keeps a callback that can call back into its owner.
///
/// The slot is empty while the callback runs, so a nested call finds nothing to run and the
/// callback can register another one. It goes back into the slot afterwards, unless it was
/// replaced or cleared meanwhile.
pub struct CallbackSlot<T> {
    value: Cell<Option<T>>,
    generation: Cell<u64>,
    running_depth: Cell<usize>,
}

impl<T> Default for CallbackSlot<T> {
    fn default() -> Self {
        Self {
            value: Cell::new(None),
            generation: Cell::new(0),
            running_depth: Cell::new(0),
        }
    }
}

impl<T> CallbackSlot<T> {
    /// Registers a callback. A running callback that it replaces is dropped once it returns.
    pub fn set(&self, value: T) {
        self.replace(Some(value));
    }

    /// Empties the slot. A running callback is dropped once it returns.
    pub fn clear(&self) {
        self.replace(None);
    }

    /// Changes what the slot holds, like [`Self::set`] and [`Self::clear`], and returns what it
    /// held.
    pub fn replace(&self, value: Option<T>) -> Option<T> {
        self.generation.set(self.generation.get().wrapping_add(1));
        self.value.replace(value)
    }

    /// Takes the callback out of the slot. A running callback isn't in the slot, so it still goes
    /// back into it.
    pub fn take(&self) -> Option<T> {
        self.value.take()
    }

    /// Whether the slot holds a callback, which it doesn't while the callback runs.
    pub fn is_some(&self) -> bool {
        let value = self.value.take();
        let is_some = value.is_some();
        self.value.set(value);
        is_some
    }

    /// Whether a callback taken from this slot via [`Self::with`] is currently running.
    pub fn is_running(&self) -> bool {
        self.running_depth.get() > 0
    }

    /// Calls `run` with the callback, or returns `None` if the slot is empty.
    pub fn with<R>(&self, run: impl FnOnce(&mut T) -> R) -> Option<R> {
        let value = self.value.take()?;
        self.running_depth.set(self.running_depth.get() + 1);
        let mut running = RunningCallback {
            value: Some(value),
            generation: self.generation.get(),
            slot: self,
        };
        running.value.as_mut().map(run)
    }

    /// Calls `run` like [`Self::with`], and again if the callback was replaced meanwhile. Returns
    /// `None` if the slot is cleared or the callback changes each time.
    pub fn query<R>(&self, mut run: impl FnMut(&mut T) -> R) -> Option<R> {
        const MAX_ATTEMPTS: usize = 4;
        for _ in 0..MAX_ATTEMPTS {
            let generation = self.generation.get();
            let result = self.with(&mut run)?;
            if self.generation.get() == generation {
                return Some(result);
            }
        }
        None
    }
}

/// Puts a callback back into its slot, also when it panics.
struct RunningCallback<'a, T> {
    slot: &'a CallbackSlot<T>,
    value: Option<T>,
    generation: u64,
}

impl<T> Drop for RunningCallback<'_, T> {
    fn drop(&mut self) {
        self.slot
            .running_depth
            .set(self.slot.running_depth.get() - 1);
        if self.slot.generation.get() == self.generation {
            self.slot.value.set(self.value.take());
        }
    }
}

/// The callbacks through which a [`PlatformWindow`](crate::PlatformWindow) reports to GPUI.
///
/// GPUI registers all of them when it opens the window, except for the input handler, which comes
/// and goes with the focused text input. A platform calls the ones it has a source for. Call them
/// outside of any window update.
#[derive(Default)]
#[expect(missing_docs)]
pub struct WindowCallbacks {
    pub request_frame: CallbackSlot<Box<dyn FnMut(RequestFrameOptions)>>,
    pub input: CallbackSlot<Box<dyn FnMut(PlatformInput) -> DispatchEventResult>>,
    pub input_handler: CallbackSlot<PlatformInputHandler>,
    pub active_status_change: CallbackSlot<Box<dyn FnMut(bool)>>,
    pub visibility_change: CallbackSlot<Box<dyn FnMut(WindowVisibility)>>,
    pub hover_status_change: CallbackSlot<Box<dyn FnMut(bool)>>,
    pub resize: CallbackSlot<Box<dyn FnMut(Size<Pixels>, f32)>>,
    pub moved: CallbackSlot<Box<dyn FnMut()>>,
    pub display_changed: CallbackSlot<Box<dyn FnMut()>>,
    pub should_close: CallbackSlot<Box<dyn FnMut() -> bool>>,
    pub close: CallbackSlot<Box<dyn FnOnce()>>,
    pub appearance_changed: CallbackSlot<Box<dyn FnMut()>>,
    pub button_layout_changed: CallbackSlot<Box<dyn FnMut()>>,
    pub insets_changed: CallbackSlot<Box<dyn FnMut(WindowInsets)>>,
    pub visual_viewport_changed: CallbackSlot<Box<dyn FnMut()>>,
    pub hit_test_window_control:
        CallbackSlot<Box<dyn FnMut(Point<Pixels>) -> Option<WindowControlArea>>>,
    pub hit_test_native_view: CallbackSlot<Box<dyn FnMut(Point<Pixels>) -> Option<NativeViewId>>>,
    pub native_view_focused: CallbackSlot<Box<dyn FnMut(NativeViewId)>>,
    pub key_down_before_native_view: CallbackSlot<Box<dyn FnMut(KeyDownEvent) -> bool>>,
    #[cfg(target_os = "macos")]
    pub move_tab_to_new_window: CallbackSlot<Box<dyn FnMut()>>,
    #[cfg(target_os = "macos")]
    pub merge_all_windows: CallbackSlot<Box<dyn FnMut()>>,
    #[cfg(target_os = "macos")]
    pub select_previous_tab: CallbackSlot<Box<dyn FnMut()>>,
    #[cfg(target_os = "macos")]
    pub select_next_tab: CallbackSlot<Box<dyn FnMut()>>,
    #[cfg(target_os = "macos")]
    pub toggle_tab_bar: CallbackSlot<Box<dyn FnMut()>>,
}

impl WindowCallbacks {
    /// Passes input to GPUI and returns whether GPUI handled it. Input that arrives while GPUI
    /// handles other input is dropped.
    pub fn dispatch_input(&self, input: PlatformInput) -> bool {
        let result = self.input.with(|callback| callback(input));
        result.is_some_and(|result| !result.propagate)
    }

    /// Reports what `visibility` returns after the running update, during which the system can
    /// already tell a window of a change. GPUI ignores a visibility that it knows.
    pub fn report_visibility(
        self: &Rc<Self>,
        executor: &ForegroundExecutor,
        visibility: impl FnOnce() -> WindowVisibility + 'static,
    ) {
        let callbacks = self.clone();
        executor
            .spawn(async move {
                let visibility = visibility();
                let callback = &callbacks.visibility_change;
                callback.with(|callback| callback(visibility));
            })
            .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FileDropEvent;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn slot() -> CallbackSlot<&'static str> {
        let slot = CallbackSlot::default();
        slot.set("first");
        slot
    }

    #[test]
    fn a_callback_is_out_of_its_slot_only_while_it_runs() {
        let slot = slot();
        let nested = slot.with(|_| (slot.is_some(), slot.with(|_| ()), slot.take()));
        assert_eq!(nested, Some((false, None, None)));
        assert!(slot.is_some());
        assert_eq!(slot.with(|callback| *callback), Some("first"));
        assert_eq!(slot.take(), Some("first"));
        assert!(!slot.is_some());
        assert_eq!(slot.with(|callback| *callback), None);
    }

    #[test]
    fn a_running_callback_does_not_return_over_a_later_change() {
        let slot = slot();
        slot.with(|_| slot.set("second"));
        assert_eq!(slot.with(|callback| *callback), Some("second"));

        slot.with(|_| {
            slot.set("third");
            assert_eq!(slot.take(), Some("third"));
        });
        assert_eq!(slot.take(), None);

        slot.set("fourth");
        slot.with(|_| slot.clear());
        assert_eq!(slot.take(), None);
    }

    #[test]
    fn a_query_asks_again_when_its_callback_is_replaced() {
        let slot = CallbackSlot::default();
        let replaced_until = |last| {
            slot.set(1);
            let answer = slot.query(|callback| {
                if *callback < last {
                    slot.set(*callback + 1);
                }
                *callback
            });
            (answer, slot.take())
        };
        assert_eq!(replaced_until(1), (Some(1), Some(1)));
        assert_eq!(replaced_until(4), (Some(4), Some(4)));
        assert_eq!(replaced_until(5), (None, Some(5)));

        slot.set(1);
        assert_eq!(slot.query(|_| slot.clear()), None);
        assert_eq!(slot.take(), None);
    }

    #[test]
    fn a_callback_that_panics_returns_to_its_slot() {
        let slot = slot();
        let panics = |change: fn(&CallbackSlot<&'static str>)| {
            catch_unwind(AssertUnwindSafe(|| {
                slot.with(|_| {
                    change(&slot);
                    panic!("in a callback");
                })
            }))
            .is_err()
        };
        assert!(panics(|_| {}));
        assert_eq!(slot.with(|callback| *callback), Some("first"));
        assert!(panics(|slot| slot.set("second")));
        assert_eq!(slot.with(|callback| *callback), Some("second"));
    }

    #[test]
    fn callback_slot_reports_running_during_with_and_recovers_after_panic() {
        let slot = slot();
        assert!(!slot.is_running());

        slot.with(|_| {
            assert!(slot.is_running());
            slot.set("nested");
            slot.with(|_| {
                assert!(slot.is_running());
            });
            assert!(slot.is_running());
        });
        assert!(!slot.is_running());

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            slot.with(|_| {
                assert!(slot.is_running());
                panic!("in a callback");
            });
        }))
        .is_err();
        assert!(panicked);
        assert!(!slot.is_running());
    }

    #[test]
    fn a_dropped_callback_can_use_the_slot() {
        struct Registers(Rc<CallbackSlot<Option<Self>>>);

        impl Drop for Registers {
            fn drop(&mut self) {
                self.0.set(None);
            }
        }

        let slot = Rc::new(CallbackSlot::default());
        slot.set(Some(Registers(slot.clone())));
        slot.clear();
        assert!(slot.take().is_some());

        slot.set(Some(Registers(slot.clone())));
        slot.with(|_| slot.clear());
        assert!(slot.take().is_some());
    }

    #[test]
    fn input_is_handled_unless_it_propagates() {
        let callbacks = WindowCallbacks::default();
        let input = || PlatformInput::FileDrop(FileDropEvent::Exited);
        assert!(!callbacks.dispatch_input(input()));
        for propagate in [true, false] {
            callbacks.input.set(Box::new(move |_| DispatchEventResult {
                propagate,
                default_prevented: false,
            }));
            assert_eq!(callbacks.dispatch_input(input()), !propagate);
        }
    }

    #[crate::test]
    fn a_visibility_is_read_after_the_update(cx: &mut crate::TestAppContext) {
        let callbacks = Rc::new(WindowCallbacks::default());
        let reported = Rc::new(Cell::new(None));
        let visibility = Rc::new(Cell::new(WindowVisibility::Visible));
        callbacks.visibility_change.set(Box::new({
            let reported = reported.clone();
            move |visibility| reported.set(Some(visibility))
        }));
        callbacks.report_visibility(cx.foreground_executor(), {
            let visibility = visibility.clone();
            move || visibility.get()
        });
        visibility.set(WindowVisibility::Hidden);
        assert_eq!(reported.get(), None);
        cx.run_until_parked();
        assert_eq!(reported.get(), Some(WindowVisibility::Hidden));
    }
}
