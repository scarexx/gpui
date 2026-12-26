use std::{
    cell::{Ref, RefCell},
    io::{self, Read as _, Write as _},
    os::unix::net::UnixStream,
    rc::Rc,
    sync::{Arc, Mutex},
    time::Duration,
};

use calloop::EventLoop;
use gpui::{Bounds, GraphicalEnvironment, WindowKind, point, popup::PopupOptions, px, size};
use wayland_client::{
    Connection, Dispatch, Proxy, WEnum,
    protocol::{wl_keyboard, wl_seat},
};

use super::{
    Globals, WaylandClientState, WaylandClientStatePtr, WaylandConnection, WaylandWindow,
    WaylandWindowStatePtr,
};
use crate::linux::LinuxCommon;

/// A client of a compositor that announces its globals and then stays silent.
/// The test plays the compositor's events, without a display server or a GPU.
pub(in crate::linux::wayland) struct TestClient {
    pub(super) wayland: WaylandConnection,
    event_loop: EventLoop<'static, ()>,
    compositor: UnixStream,
    requests: Arc<Mutex<Vec<Request>>>,
}

/// What the client asked the compositor for. The arguments are words of the message, so a string
/// takes several of them.
struct Request {
    object: u32,
    opcode: u16,
    arguments: Vec<u32>,
}

/// What the compositor tells about its globals. The name of a global is a number.
#[derive(Clone, Copy, Debug)]
pub(in crate::linux::wayland) enum RegistryEvent {
    Global(u32, &'static str, u32),
    GlobalRemove(u32),
}

pub(super) const FIRST_SEAT: u32 = 3;

const GLOBALS: [RegistryEvent; 5] = [
    RegistryEvent::Global(1, "wl_compositor", 6),
    RegistryEvent::Global(2, "wl_shm", 1),
    RegistryEvent::Global(FIRST_SEAT, "wl_seat", 7),
    RegistryEvent::Global(4, "wl_output", 4),
    RegistryEvent::Global(5, "xdg_wm_base", 6),
];

impl TestClient {
    pub(in crate::linux::wayland) fn connect() -> Self {
        Self::connect_with(&[], &[])
    }

    /// Connects to a compositor that announces more globals `at_start`, and sends the events in
    /// `later` once the client has bound the globals.
    pub(super) fn connect_with(
        at_start: &'static [RegistryEvent],
        later: &'static [RegistryEvent],
    ) -> Self {
        Self::connect_inner(at_start, later, false)
    }

    pub(in crate::linux::wayland) fn connect_with_foreground_executor(
        at_start: &'static [RegistryEvent],
    ) -> Self {
        Self::connect_inner(at_start, &[], true)
    }

    fn connect_inner(
        at_start: &'static [RegistryEvent],
        later: &'static [RegistryEvent],
        foreground_executor: bool,
    ) -> Self {
        let event_loop = EventLoop::try_new().expect("event loop");
        let (common, main_receiver, power_receiver) = LinuxCommon::new(event_loop.get_signal());
        let common = Rc::new(RefCell::new(common));
        if foreground_executor {
            LinuxCommon::register_sources(
                &common,
                &event_loop.handle(),
                main_receiver,
                power_receiver,
            )
            .expect("источники событий Linux");
        }
        let (client, server) = UnixStream::pair().expect("socket pair");
        let compositor = server.try_clone().expect("the compositor's socket");
        let requests = Arc::new(Mutex::new(Vec::new()));
        std::thread::spawn({
            let requests = requests.clone();
            move || announce_globals(server, at_start, later, &requests)
        });
        let wayland = WaylandConnection::attach(
            event_loop.handle(),
            common,
            &GraphicalEnvironment::default(),
            Some(client),
            None,
        )
        .expect("connection");
        Self {
            wayland,
            event_loop,
            compositor,
            requests,
        }
    }

    /// Runs what is due on the event loop, like a write to a pipe.
    pub(in crate::linux::wayland) fn dispatch(&mut self) {
        self.try_dispatch().expect("event loop");
    }

    /// Like `dispatch`, but waits until a timer runs out or something else happens.
    pub(in crate::linux::wayland) fn wait_for_event(&mut self) {
        let limit = Duration::from_secs(10);
        self.event_loop
            .dispatch(limit, &mut ())
            .expect("event loop");
    }

    /// Like `dispatch`, for a connection that may have failed.
    pub(super) fn try_dispatch(&mut self) -> calloop::Result<()> {
        self.event_loop.dispatch(Duration::ZERO, &mut ())
    }

    /// Calls `send_requests` while the compositor doesn't read what it gets.
    pub(super) fn with_busy_compositor(&self, send_requests: impl FnOnce()) {
        let _requests = self.requests.lock().expect("requests");
        send_requests();
    }

    /// Opens a window that is never drawn. It must be dropped before the client.
    pub(in crate::linux::wayland) fn open_window(&self) -> WaylandWindow {
        self.open_window_of_kind(WindowKind::Normal, None)
    }

    /// Like `open_window`, for example for a popup, which needs a parent.
    pub(in crate::linux::wayland) fn open_window_of_kind(
        &self,
        kind: WindowKind,
        parent: Option<&WaylandWindow>,
    ) -> WaylandWindow {
        self.add_window(kind, parent.map(|parent| parent.0.clone()), None)
    }

    /// Like `open_window`, for a popup that can ask for a grab.
    pub(super) fn open_popup(
        &self,
        parent: &WaylandWindow,
        grab: bool,
    ) -> anyhow::Result<WaylandWindow> {
        let options = PopupOptions {
            parent: parent.0.handle(),
            anchor_rect: Bounds::new(point(px(200.), px(140.)), size(px(1.), px(1.))),
            anchor: Default::default(),
            gravity: Default::default(),
            constraint_adjustment: Default::default(),
            offset: Default::default(),
            grab,
        };
        let (parent, popup_grab) = self.wayland.popup_parent_and_grab(&options)?;
        let kind = WindowKind::AnchoredPopup(options);
        Ok(self.add_window(kind, Some(parent), popup_grab))
    }

    fn add_window(
        &self,
        kind: WindowKind,
        parent: Option<WaylandWindowStatePtr>,
        popup_grab: Option<(u32, wl_seat::WlSeat)>,
    ) -> WaylandWindow {
        let pointer = WaylandClientStatePtr(Rc::downgrade(&self.wayland.0));
        let mut state = self.wayland.0.borrow_mut();
        let id = state.windows.len() as u64 + 1;
        let globals = state.globals.clone();
        let window =
            WaylandWindow::without_renderer(id, globals, pointer, kind, parent, popup_grab);
        let surface_id = window.0.surface().id();
        state.register_window(surface_id, window.0.clone());
        window
    }

    pub(in crate::linux::wayland) fn globals(&self) -> Globals {
        self.state().globals.clone()
    }

    pub(super) fn state(&self) -> Ref<'_, WaylandClientState> {
        self.wayland.0.borrow()
    }

    pub(super) fn state_mut(&self) -> std::cell::RefMut<'_, WaylandClientState> {
        self.wayland.0.borrow_mut()
    }

    pub(super) fn enable_keyboard(&self) -> wl_keyboard::WlKeyboard {
        let seat = self.state().wl_seat.clone();
        self.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Keyboard),
            },
        );
        self.state().wl_keyboard.clone().expect("клавиатура")
    }

    pub(super) fn connection(&self) -> Connection {
        let backend = self.state().wl_seat.backend().upgrade();
        Connection::from_backend(backend.expect("backend"))
    }

    pub(super) fn send<P>(&self, proxy: &P, event: P::Event)
    where
        P: Proxy + 'static,
        WaylandClientStatePtr: Dispatch<P, ()>,
    {
        self.send_with_data(proxy, event, &());
    }

    /// Like `send`, for an object that was created with `data`.
    pub(in crate::linux::wayland) fn send_with_data<P, D>(
        &self,
        proxy: &P,
        event: P::Event,
        data: &D,
    ) where
        P: Proxy + 'static,
        WaylandClientStatePtr: Dispatch<P, D>,
    {
        let queue = self.state().globals.qh.clone();
        let mut client = WaylandClientStatePtr(Rc::downgrade(&self.wayland.0));
        <WaylandClientStatePtr as Dispatch<P, D>>::event(
            &mut client,
            proxy,
            event,
            data,
            &self.connection(),
            &queue,
        );
        client.send_pending_mouse_move();
    }

    /// Sends an event over the connection and lets the client handle it.
    pub(in crate::linux::wayland) fn emit(&mut self, object: u32, opcode: u16, arguments: &[u32]) {
        self.emit_together(object, &[(opcode, arguments.to_vec())]);
    }

    /// Like `emit`, for events that the client finds together, as after it was busy.
    pub(super) fn emit_together(&mut self, object: u32, events: &[(u16, Vec<u32>)]) {
        for (opcode, arguments) in events {
            self.queue(object, *opcode, arguments);
        }
        self.dispatch();
    }

    /// Sends an event over the connection, which the client handles at the next `dispatch`.
    pub(in crate::linux::wayland) fn queue(&mut self, object: u32, opcode: u16, arguments: &[u32]) {
        let arguments = arguments
            .iter()
            .flat_map(|argument| argument.to_ne_bytes())
            .collect::<Vec<_>>();
        send_event(&mut self.compositor, object, opcode.into(), &arguments).expect("event");
    }

    /// The arguments of every such request that the compositor received, in order.
    pub(in crate::linux::wayland) fn requests(&self, object: u32, opcode: u16) -> Vec<Vec<u32>> {
        self.connection().roundtrip().expect("round trip");
        let requests = self.requests.lock().expect("requests");
        requests
            .iter()
            .filter(|request| (request.object, request.opcode) == (object, opcode))
            .map(|request| request.arguments.clone())
            .collect()
    }

    /// The arguments of the last such request that the compositor received.
    pub(in crate::linux::wayland) fn last_request(
        &self,
        object: u32,
        opcode: u16,
    ) -> Option<Vec<u32>> {
        self.requests(object, opcode).pop()
    }
}

/// Answers `wl_display.get_registry` and `wl_display.sync` until the client disconnects.
fn announce_globals(
    mut socket: UnixStream,
    at_start: &[RegistryEvent],
    later: &[RegistryEvent],
    requests: &Mutex<Vec<Request>>,
) -> io::Result<()> {
    const DISPLAY: u32 = 1;
    const SYNC: u32 = 0;
    const GET_REGISTRY: u32 = 1;

    let mut registry = 0;
    let mut syncs = 0;
    loop {
        let object = read_word(&mut socket)?;
        let size_and_opcode = read_word(&mut socket)?;
        let mut arguments = vec![0; (size_and_opcode >> 16) as usize - 8];
        socket.read_exact(&mut arguments)?;
        requests.lock().expect("requests").push(Request {
            object,
            opcode: size_and_opcode as u16,
            arguments: arguments
                .chunks_exact(4)
                .map(|word| u32::from_ne_bytes([word[0], word[1], word[2], word[3]]))
                .collect(),
        });
        if object != DISPLAY {
            continue;
        }
        let new_object =
            u32::from_ne_bytes([arguments[0], arguments[1], arguments[2], arguments[3]]);
        match size_and_opcode & 0xffff {
            SYNC => {
                // The client syncs first to receive the globals, and again after it bound them.
                syncs += 1;
                if syncs == 2 {
                    send_registry_events(&mut socket, registry, later)?;
                }
                send_event(&mut socket, new_object, 0, &0u32.to_ne_bytes())?;
            }
            GET_REGISTRY => {
                registry = new_object;
                send_registry_events(&mut socket, registry, &GLOBALS)?;
                send_registry_events(&mut socket, registry, at_start)?;
            }
            _ => {}
        }
    }
}

fn send_registry_events(
    socket: &mut UnixStream,
    registry: u32,
    events: &[RegistryEvent],
) -> io::Result<()> {
    for event in events {
        match *event {
            RegistryEvent::Global(name, interface, version) => {
                let mut global = name.to_ne_bytes().to_vec();
                global.extend((interface.len() as u32 + 1).to_ne_bytes());
                global.extend(interface.as_bytes());
                // The terminating NUL, then padding to a whole word.
                global.push(0);
                global.resize(global.len().next_multiple_of(4), 0);
                global.extend(version.to_ne_bytes());
                send_event(socket, registry, 0, &global)?;
            }
            RegistryEvent::GlobalRemove(name) => {
                send_event(socket, registry, 1, &name.to_ne_bytes())?;
            }
        }
    }
    Ok(())
}

fn read_word(socket: &mut UnixStream) -> io::Result<u32> {
    let mut word = [0; 4];
    socket.read_exact(&mut word)?;
    Ok(u32::from_ne_bytes(word))
}

fn send_event(
    socket: &mut UnixStream,
    object: u32,
    opcode: u32,
    arguments: &[u8],
) -> io::Result<()> {
    let mut message = object.to_ne_bytes().to_vec();
    message.extend((((arguments.len() as u32 + 8) << 16) | opcode).to_ne_bytes());
    message.extend(arguments);
    socket.write_all(&message)
}

mod pinch_target_wire {
    use super::{Rc, RefCell, RegistryEvent, TestClient, WEnum, WaylandWindow, wl_seat};
    use gpui::{
        DispatchEventResult, Pixels, PlatformInput, PlatformWindow as _, Point, TouchPhase,
        degrees, point, px,
    };
    use wayland_client::protocol::wl_pointer;
    use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1 as pinch;

    struct PinchTargetTest {
        client: TestClient,
        pointer: wl_pointer::WlPointer,
        pinch: pinch::ZwpPointerGesturePinchV1,
    }

    impl PinchTargetTest {
        fn connect() -> Self {
            const GESTURES: RegistryEvent = RegistryEvent::Global(6, "zwp_pointer_gestures_v1", 3);
            let client = TestClient::connect_with(&[GESTURES], &[]);
            let seat = client.state().wl_seat.clone();
            client.send(
                &seat,
                wl_seat::Event::Capabilities {
                    capabilities: WEnum::Value(wl_seat::Capability::Pointer),
                },
            );
            let (pointer, pinch) = {
                let state = client.state();
                (
                    state.wl_pointer.clone().expect("the seat has a pointer"),
                    state
                        .pinch_gesture
                        .clone()
                        .expect("the seat has a pinch gesture"),
                )
            };
            Self {
                client,
                pointer,
                pinch,
            }
        }

        fn enter(&self, window: &WaylandWindow, serial: u32, surface_x: f64, surface_y: f64) {
            self.client.send(
                &self.pointer,
                wl_pointer::Event::Enter {
                    serial,
                    surface: window.0.surface(),
                    surface_x,
                    surface_y,
                },
            );
        }

        fn leave(&self, window: &WaylandWindow, serial: u32) {
            self.client.send(
                &self.pointer,
                wl_pointer::Event::Leave {
                    serial,
                    surface: window.0.surface(),
                },
            );
        }

        fn begin(&self, window: &WaylandWindow, serial: u32) {
            self.client.send(
                &self.pinch,
                pinch::Event::Begin {
                    serial,
                    time: serial,
                    surface: window.0.surface(),
                    fingers: 2,
                },
            );
        }

        fn update(&self, time: u32, scale: f64) {
            self.update_turned(time, scale, 0.0);
        }

        fn update_turned(&self, time: u32, scale: f64, rotation: f64) {
            self.client.send(
                &self.pinch,
                pinch::Event::Update {
                    time,
                    dx: 0.0,
                    dy: 0.0,
                    scale,
                    rotation,
                },
            );
        }

        fn end(&self, serial: u32, phase: TouchPhase) {
            self.client.send(
                &self.pinch,
                pinch::Event::End {
                    serial,
                    time: serial,
                    cancelled: i32::from(phase == TouchPhase::Cancelled),
                },
            );
        }
    }

    type PinchSample = (TouchPhase, Point<Pixels>, f32);

    fn record_pinches(window: &WaylandWindow) -> Rc<RefCell<Vec<PinchSample>>> {
        let pinches = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let pinches = pinches.clone();
            move |input| {
                if let PlatformInput::Pinch(event) = input {
                    pinches
                        .borrow_mut()
                        .push((event.phase, event.position, event.delta));
                }
                DispatchEventResult::default()
            }
        }));
        pinches
    }

    #[test]
    fn keeps_delivering_to_the_begin_surface_after_pointer_focus_changes() {
        use TouchPhase::{Cancelled, Ended, Moved, Started};

        let test = PinchTargetTest::connect();
        let window_a = test.client.open_window();
        let window_b = test.client.open_window();
        let pinches_a = record_pinches(&window_a);
        let pinches_b = record_pinches(&window_b);

        test.enter(&window_a, 1, 20.0, 35.0);
        test.begin(&window_a, 2);
        test.leave(&window_a, 3);
        test.enter(&window_b, 4, 90.0, 120.0);
        test.update(5, 1.5);
        test.end(6, Ended);

        let first_center = point(px(20.0), px(35.0));
        assert_eq!(
            &*pinches_a.borrow(),
            &[
                (Started, first_center, 0.0),
                (Moved, first_center, 0.5),
                (Ended, first_center, 0.0),
            ]
        );
        assert_eq!(&*pinches_b.borrow(), &[]);

        test.leave(&window_b, 7);
        test.enter(&window_a, 8, 25.0, 40.0);
        test.begin(&window_a, 9);
        test.leave(&window_a, 10);
        test.update(11, 1.25);
        test.end(12, Cancelled);

        let cancelled_center = point(px(25.0), px(40.0));
        assert_eq!(
            &pinches_a.borrow()[3..],
            &[
                (Started, cancelled_center, 0.0),
                (Moved, cancelled_center, 0.25),
                (Cancelled, cancelled_center, 0.0),
            ]
        );
        assert_eq!(&*pinches_b.borrow(), &[]);

        test.enter(&window_b, 13, 100.0, 130.0);
        test.begin(&window_b, 14);
        test.update(15, 0.75);
        test.end(16, Ended);

        let next_center = point(px(100.0), px(130.0));
        assert_eq!(
            &*pinches_b.borrow(),
            &[
                (Started, next_center, 0.0),
                (Moved, next_center, -0.25),
                (Ended, next_center, 0.0),
            ]
        );
        assert_eq!(pinches_a.borrow().len(), 6);
    }

    #[test]
    fn keeps_the_last_position_of_the_original_window_when_focus_is_lost() {
        let test = PinchTargetTest::connect();
        let window = test.client.open_window();
        let events = record_pinches(&window);
        test.enter(&window, 1, 15.0, 25.0);
        test.begin(&window, 2);
        test.client.send(
            &test.pointer,
            wl_pointer::Event::Motion {
                time: 3,
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        test.leave(&window, 4);
        test.end(5, TouchPhase::Cancelled);
        assert_eq!(
            &*events.borrow(),
            &[
                (TouchPhase::Started, point(px(15.0), px(25.0)), 0.0),
                (TouchPhase::Cancelled, point(px(30.0), px(40.0)), 0.0),
            ]
        );
    }

    #[test]
    fn uses_the_original_windows_new_position_on_reentry() {
        let test = PinchTargetTest::connect();
        let window = test.client.open_window();
        let other = test.client.open_window();
        let events = record_pinches(&window);
        let unrelated = record_pinches(&other);
        test.enter(&window, 1, 16.0, 24.0);
        test.begin(&window, 2);
        test.leave(&window, 3);
        test.enter(&other, 4, 80.0, 90.0);
        test.leave(&other, 5);
        test.enter(&window, 6, 12.0, 18.0);
        test.update(7, 1.5);
        test.leave(&window, 8);
        test.end(9, TouchPhase::Ended);
        let new_position = point(px(12.0), px(18.0));
        assert_eq!(
            &*events.borrow(),
            &[
                (TouchPhase::Started, point(px(16.0), px(24.0)), 0.0),
                (TouchPhase::Moved, new_position, 0.5),
                (TouchPhase::Ended, new_position, 0.0),
            ]
        );
        assert!(unrelated.borrow().is_empty());
    }

    #[test]
    fn does_not_retarget_the_remaining_events_when_the_begin_surface_closes() {
        let test = PinchTargetTest::connect();
        let window_a = test.client.open_window();
        let window_b = test.client.open_window();
        let pinches_a = record_pinches(&window_a);
        let pinches_b = record_pinches(&window_b);

        test.enter(&window_a, 1, 20.0, 35.0);
        test.begin(&window_a, 2);
        test.leave(&window_a, 3);
        test.enter(&window_b, 4, 90.0, 120.0);
        assert_eq!(
            &*pinches_a.borrow(),
            &[(TouchPhase::Started, point(px(20.0), px(35.0)), 0.0)]
        );
        drop(window_a);
        test.update(5, 1.5);
        test.end(6, TouchPhase::Ended);

        assert_eq!(&*pinches_b.borrow(), &[]);
    }

    #[test]
    fn reports_each_turn_since_the_last_event() {
        let test = PinchTargetTest::connect();
        let window = test.client.open_window();
        let steps = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let steps = steps.clone();
            move |input| {
                if let PlatformInput::Pinch(event) = input {
                    let step = (event.phase, event.delta, event.rotation);
                    steps.borrow_mut().push(step);
                }
                DispatchEventResult::default()
            }
        }));
        test.begin(&window, 1);
        test.update_turned(2, 1.0, 30.0);
        test.update_turned(3, 1.5, 30.0);
        test.update_turned(4, 1.5, -12.5);
        test.update(5, 1.5);
        test.end(6, TouchPhase::Ended);
        assert_eq!(
            &*steps.borrow(),
            &[
                (TouchPhase::Started, 0.0, degrees(0.0)),
                (TouchPhase::Moved, 0.0, degrees(30.0)),
                (TouchPhase::Moved, 0.5, degrees(30.0)),
                (TouchPhase::Moved, 0.0, degrees(-12.5)),
                (TouchPhase::Moved, 0.0, degrees(0.0)),
                (TouchPhase::Ended, 0.0, degrees(0.0)),
            ]
        );
    }

    #[test]
    fn cancels_when_the_touchpad_goes_away() {
        let test = PinchTargetTest::connect();
        let window = test.client.open_window();
        let events = record_pinches(&window);
        test.enter(&window, 1, 15.0, 25.0);
        test.begin(&window, 2);
        test.update(3, 1.5);

        // The compositor sends nothing more to the gesture, not even its end.
        let seat = test.client.state().wl_seat.clone();
        test.client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::empty()),
            },
        );

        let center = point(px(15.0), px(25.0));
        assert_eq!(
            &*events.borrow(),
            &[
                (TouchPhase::Started, center, 0.0),
                (TouchPhase::Moved, center, 0.5),
                (TouchPhase::Cancelled, center, 0.0),
            ]
        );
    }
}

mod hold_gesture_wire {
    use super::{Rc, RefCell, RegistryEvent, TestClient, WEnum, wl_seat};
    use gpui::{
        DispatchEventResult, PlatformInput, PlatformWindow as _, ScrollDelta, TouchPhase, point, px,
    };
    use wayland_client::protocol::wl_pointer;
    use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1 as hold;

    fn connect(gestures: &'static [RegistryEvent]) -> TestClient {
        let client = TestClient::connect_with(gestures, &[]);
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        client
    }

    #[test]
    fn fingers_that_rest_on_the_touchpad_start_a_scroll() {
        let client = connect(&[RegistryEvent::Global(6, "zwp_pointer_gestures_v1", 3)]);
        let window = client.open_window();
        let phases = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let phases = phases.clone();
            move |input| {
                if let PlatformInput::Scroll(event) = input {
                    assert_eq!(event.position, point(px(20.0), px(35.0)));
                    let ScrollDelta::Pixels(delta) = event.delta else {
                        panic!("expected a precise scroll");
                    };
                    assert_eq!(delta, point(px(0.0), px(0.0)));
                    phases.borrow_mut().push(event.touch_phase);
                }
                DispatchEventResult::default()
            }
        }));
        let pointer = client.state().wl_pointer.clone().expect("a pointer");
        let hold = client.state().hold_gesture.clone().expect("a hold gesture");
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 20.0,
                surface_y: 35.0,
            },
        );

        for cancelled in [0, 1] {
            client.send(
                &hold,
                hold::Event::Begin {
                    serial: 2,
                    time: 2,
                    surface: window.0.surface(),
                    fingers: 2,
                },
            );
            client.send(
                &hold,
                hold::Event::End {
                    serial: 3,
                    time: 3,
                    cancelled,
                },
            );
        }
        assert_eq!(
            *phases.borrow(),
            [
                TouchPhase::Started,
                TouchPhase::Ended,
                TouchPhase::Started,
                TouchPhase::Cancelled,
            ]
        );
    }

    #[test]
    fn older_compositors_get_no_request_for_a_hold_gesture() {
        let client = connect(&[RegistryEvent::Global(6, "zwp_pointer_gestures_v1", 2)]);
        assert!(client.state().pinch_gesture.is_some());
        assert!(client.state().hold_gesture.is_none());
    }
}
