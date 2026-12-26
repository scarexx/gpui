//! Drags text out of a window into another Wayland client, with a virtual pointer.
use super::*;
use crate::linux::shared_memory::SharedMemory;
use futures::channel::mpsc;
use gpui::{Empty, ExternalDragPayload, ExternalPaths, TextDrag};
use std::{
    io::Read as _,
    os::{fd::AsFd as _, unix::net::UnixStream},
    time::Instant,
};
use wayland_client::{
    Connection, Dispatch, EventQueue, QueueHandle, WEnum, delegate_noop, event_created_child,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{
        wl_buffer, wl_compositor, wl_data_device, wl_data_device_manager, wl_data_offer,
        wl_pointer::ButtonState, wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface,
    },
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

const LEFT_BUTTON: u32 = 0x110;
/// The size of the output in linux-window-tests.sh.
const OUTPUT: (u32, u32) = (1024, 768);
const PLAIN: &str = "näive\ntext";
const HTML: &str = "<b>text</b>";

#[derive(Default)]
struct Heard {
    size: (i32, i32),
    is_configured: bool,
    offer: Option<wl_data_offer::WlDataOffer>,
    offered: Vec<String>,
    is_over: bool,
    is_dropped: bool,
}

/// Another program with one window.
struct Target {
    queue: EventQueue<Heard>,
    heard: Heard,
    pointer: zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
    _connection: Connection,
    _memory: SharedMemory,
    started: Instant,
}

impl Target {
    fn open() -> Self {
        let connection = Connection::connect_to_env().unwrap();
        let (globals, queue) = registry_queue_init::<Heard>(&connection).unwrap();
        let handle = queue.handle();
        let compositor: wl_compositor::WlCompositor = globals.bind(&handle, 1..=4, ()).unwrap();
        let shm: wl_shm::WlShm = globals.bind(&handle, 1..=1, ()).unwrap();
        let seat: wl_seat::WlSeat = globals.bind(&handle, 1..=5, ()).unwrap();
        let wm_base: xdg_wm_base::XdgWmBase = globals.bind(&handle, 1..=1, ()).unwrap();
        let data: wl_data_device_manager::WlDataDeviceManager =
            globals.bind(&handle, 3..=3, ()).unwrap();
        let pointers: zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1 =
            globals.bind(&handle, 1..=1, ()).unwrap();
        let pointer = pointers.create_virtual_pointer(Some(&seat), &handle, ());
        data.get_data_device(&seat, &handle, ());

        let surface = compositor.create_surface(&handle, ());
        let xdg_surface = wm_base.get_xdg_surface(&surface, &handle, ());
        let toplevel = xdg_surface.get_toplevel(&handle, ());
        toplevel.set_app_id("text-drop-target".into());
        surface.commit();

        let (width, height) = (OUTPUT.0 as i32, OUTPUT.1 as i32);
        let (memory, file) = SharedMemory::new((width * height) as usize).unwrap();
        let pool = shm.create_pool(file.as_fd(), width * height * 4, &handle, ());
        let mut target = Self {
            queue,
            heard: Heard::default(),
            pointer,
            _connection: connection,
            _memory: memory,
            started: Instant::now(),
        };
        target.wait_until("the target is configured", |heard| heard.is_configured);
        // Without a size the window can choose its own.
        let (width, height) = match target.heard.size {
            (0, _) | (_, 0) => (400, 300),
            size => size,
        };
        let format = wl_shm::Format::Xrgb8888;
        let buffer = pool.create_buffer(0, width, height, width * 4, format, &handle, ());
        surface.attach(Some(&buffer), 0, 0);
        surface.damage(0, 0, width, height);
        surface.commit();
        target.queue.roundtrip(&mut target.heard).unwrap();
        target
    }

    fn wait_until(&mut self, what: &str, is_done: impl Fn(&Heard) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            self.queue.roundtrip(&mut self.heard).unwrap();
            if is_done(&self.heard) {
                return;
            }
            assert!(Instant::now() < deadline, "timed out before {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn time(&self) -> u32 {
        self.started.elapsed().as_millis() as u32
    }

    fn move_to(&mut self, x: u32) {
        let (width, height) = OUTPUT;
        self.pointer
            .motion_absolute(self.time(), x, height / 2, width, height);
        self.pointer.frame();
        self.queue.roundtrip(&mut self.heard).unwrap();
    }

    fn press(&mut self, state: ButtonState) {
        self.pointer.button(self.time(), LEFT_BUTTON, state);
        self.pointer.frame();
        self.queue.roundtrip(&mut self.heard).unwrap();
    }

    fn read(&mut self, mime_type: &str) -> String {
        let (mut reader, writer) = UnixStream::pair().unwrap();
        let offer = self.heard.offer.as_ref().unwrap();
        offer.receive(mime_type.to_owned(), writer.as_fd());
        self.queue.roundtrip(&mut self.heard).unwrap();
        drop(writer);
        reader
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut contents = String::new();
        reader.read_to_string(&mut contents).unwrap();
        contents
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Heard {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for Heard {
    fn event(
        _: &mut Self,
        wm_base: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for Heard {
    fn event(
        heard: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            heard.is_configured = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for Heard {
    fn event(
        heard: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel::Event::Configure { width, height, .. } = event {
            heard.size = (width, height);
        }
    }
}

impl Dispatch<wl_data_device::WlDataDevice, ()> for Heard {
    fn event(
        heard: &mut Self,
        _: &wl_data_device::WlDataDevice,
        event: wl_data_device::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_device::Event::DataOffer { .. } => heard.offered.clear(),
            wl_data_device::Event::Enter { serial, id, .. } => {
                let copy = wl_data_device_manager::DndAction::Copy;
                if let Some(offer) = &id {
                    offer.accept(serial, Some("text/html".into()));
                    offer.set_actions(copy, copy);
                }
                heard.offer = id;
                heard.is_over = true;
            }
            wl_data_device::Event::Leave => heard.is_over = false,
            wl_data_device::Event::Drop => heard.is_dropped = true,
            _ => {}
        }
    }

    event_created_child!(Heard, wl_data_device::WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, ()),
    ]);
}

impl Dispatch<wl_data_offer::WlDataOffer, ()> for Heard {
    fn event(
        heard: &mut Self,
        _: &wl_data_offer::WlDataOffer,
        event: wl_data_offer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_offer::Event::Offer { mime_type } => heard.offered.push(mime_type),
            wl_data_offer::Event::SourceActions { source_actions } => {
                let copy = wl_data_device_manager::DndAction::Copy;
                assert_eq!(source_actions, WEnum::Value(copy));
            }
            _ => {}
        }
    }
}

delegate_noop!(Heard: ignore wl_buffer::WlBuffer);
delegate_noop!(Heard: ignore wl_compositor::WlCompositor);
delegate_noop!(Heard: ignore wl_data_device_manager::WlDataDeviceManager);
delegate_noop!(Heard: ignore wl_seat::WlSeat);
delegate_noop!(Heard: ignore wl_shm::WlShm);
delegate_noop!(Heard: ignore wl_shm_pool::WlShmPool);
delegate_noop!(Heard: ignore wl_surface::WlSurface);
delegate_noop!(Heard: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
delegate_noop!(Heard: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);

struct Source {
    drops: Rc<Cell<usize>>,
}

impl Render for Source {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let drops = self.drops.clone();
        div()
            .id("source")
            .size_full()
            .on_drag("dragged", |_, _, _, cx| cx.new(|_| Empty))
            .external_drag_payload(|_: &&str, _, _| {
                let text = TextDrag::new(PLAIN).with_format("text/html", HTML.as_bytes());
                Some(ExternalDragPayload::Text(text))
            })
            .on_drop(move |_: &&str, _, _| drops.set(drops.get() + 1))
    }
}

#[test]
#[ignore = "requires a private Sway display"]
fn isolated_sway_text_is_dragged_to_another_program() {
    let platform = Rc::new(LinuxPlatform::new(WindowingModes::WAYLAND));
    run_app(platform, |cx| {
        Box::pin(async move {
            let timeout = cx.background_executor().timer(Duration::from_secs(60));
            futures::select! {
                _ = drag_text(cx).fuse() => {},
                _ = timeout.fuse() => panic!("timed out while dragging text"),
            }
        })
    });
}

/// Opens a window that Sway tiles and waits until it is drawn.
async fn open_tiled<V: Render>(
    cx: &mut AsyncApp,
    build: impl FnOnce() -> V + 'static,
) -> WindowHandle<V> {
    let (send, drawn) = oneshot::channel();
    let options = WindowOptions {
        app_id: Some("text-drag-source".into()),
        ..Default::default()
    };
    let handle = cx
        .open_window(options, move |window, cx| {
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| {
                    let _ = send.send(());
                });
            });
            cx.new(|_| build())
        })
        .await
        .unwrap();
    drawn.await.unwrap();
    handle
}

async fn drag_text(cx: &mut AsyncApp) {
    // Sway tiles the two windows next to each other, in the order in which they open.
    let drops = Rc::new(Cell::new(0));
    let source = {
        let drops = drops.clone();
        open_tiled(cx, || Source { drops }).await
    };

    let (inside, outside) = (OUTPUT.0 / 4, OUTPUT.0 * 3 / 4);
    let executor = cx.background_executor().clone();
    let mut target = executor.spawn(async move { Target::open() }).await;
    // The source redraws at its new size before the pointer comes.
    executor.timer(Duration::from_millis(300)).await;

    for comes_back in [false, true] {
        target = executor
            .spawn(async move {
                target.heard.is_dropped = false;
                target.move_to(inside);
                target.press(ButtonState::Pressed);
                for x in [inside + 20, inside + 40, outside, outside + 10] {
                    std::thread::sleep(Duration::from_millis(50));
                    target.move_to(x);
                }
                target.wait_until("the text is over the target", |heard| heard.is_over);
                assert_eq!(
                    target.heard.offered,
                    [
                        "text/html",
                        "text/plain;charset=utf-8",
                        "UTF8_STRING",
                        "text/plain"
                    ]
                );
                if comes_back {
                    target.move_to(inside);
                    target.wait_until("the text leaves the target", |heard| !heard.is_over);
                    std::thread::sleep(Duration::from_millis(100));
                    target.move_to(inside + 10);
                    std::thread::sleep(Duration::from_millis(100));
                    target.press(ButtonState::Released);
                    return target;
                }
                target.press(ButtonState::Released);
                target.wait_until("the text is dropped", |heard| heard.is_dropped);
                assert_eq!(target.read("text/html"), HTML);
                assert_eq!(target.read("text/plain;charset=utf-8"), PLAIN);
                target.heard.offer.take().unwrap().finish();
                target.queue.roundtrip(&mut target.heard).unwrap();
                target
            })
            .await;
        executor.timer(Duration::from_millis(300)).await;
        assert!(!cx.update(|cx| cx.has_active_drag()));
        assert_eq!(drops.get(), usize::from(comes_back));
    }
    source
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
}

/// Offers a file by its name and its bytes, as Chromium does with a download.
struct FileSource(Vec<u8>);

impl Render for FileSource {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let bytes = self.0.clone();
        div()
            .id("file-source")
            .size_full()
            .on_drag("dragged", |_, _, _, cx| cx.new(|_| Empty))
            .external_drag_payload(move |_: &&str, _, _| {
                let name = r#"application/octet-stream;name="a cat.pdf""#;
                let file = TextDrag::new(PLAIN).with_format(name, bytes.clone());
                Some(ExternalDragPayload::Text(file))
            })
    }
}

struct FileTarget(mpsc::UnboundedSender<ExternalPaths>);

impl Render for FileTarget {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, _| {
                let _ = this.0.unbounded_send(paths.clone());
            }))
    }
}

#[test]
#[ignore = "requires a private Sway display"]
fn isolated_sway_a_file_without_a_path_is_dropped() {
    let platform = Rc::new(LinuxPlatform::new(WindowingModes::WAYLAND));
    run_app(platform, |cx| {
        Box::pin(async move {
            let timeout = cx.background_executor().timer(Duration::from_secs(60));
            futures::select! {
                _ = drop_file(cx).fuse() => {},
                _ = timeout.fuse() => panic!("timed out while dropping a file"),
            }
        })
    });
}

async fn drop_file(cx: &mut AsyncApp) {
    // Sway tiles the windows next to each other: the source, the one with the pointer, the target.
    let bytes: Vec<u8> = (0..300_000).map(|at| at as u8).collect();
    let source = {
        let bytes = bytes.clone();
        open_tiled(cx, || FileSource(bytes)).await
    };
    let executor = cx.background_executor().clone();
    let mut pointer = executor.spawn(async move { Target::open() }).await;
    let (send, mut dropped) = mpsc::unbounded();
    let target = open_tiled(cx, || FileTarget(send)).await;
    executor.timer(Duration::from_millis(300)).await;

    let (from, to) = (OUTPUT.0 / 6, OUTPUT.0 * 5 / 6);
    let _pointer = executor
        .spawn(async move {
            pointer.move_to(from);
            pointer.press(ButtonState::Pressed);
            for x in [from + 20, from + 40, to, to + 10] {
                std::thread::sleep(Duration::from_millis(50));
                pointer.move_to(x);
            }
            std::thread::sleep(Duration::from_millis(100));
            pointer.press(ButtonState::Released);
            pointer
        })
        .await;
    let paths = dropped.next().await.unwrap();
    let [path] = paths.paths() else {
        panic!("unexpected paths: {paths:?}");
    };
    assert!(path.ends_with("a cat.pdf"));
    assert!(std::fs::read(path).unwrap() == bytes);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    executor.timer(Duration::from_millis(300)).await;
    assert!(!cx.update(|cx| cx.has_active_drag()));
    for window in [source.into(), target.into()] {
        let window: gpui::AnyWindowHandle = window;
        window
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();
    }
}
