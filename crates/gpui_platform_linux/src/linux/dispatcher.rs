use calloop::PostAction;

use std::{sync::Arc, thread, time::Duration};

use gpui::{
    PlatformDispatcher, Priority, PriorityQueueSender, RunnableVariant, ThreadPriority, TimerQueue,
    WakeQueueReceiver, WakeQueueSender, run_runnable, spawn_background_threads,
};

/// Ends the process if the task panics, as on macOS and Windows, instead of the thread that
/// ran it.
fn run_background_task(runnable: RunnableVariant) {
    let abort_on_unwind = gpui_util::defer(|| std::process::abort());
    run_runnable(runnable);
    abort_on_unwind.abort();
}

pub(crate) struct LinuxDispatcher {
    main_sender: PriorityQueueCalloopSender<RunnableVariant>,
    timers: Arc<TimerQueue>,
    background_sender: PriorityQueueSender<RunnableVariant>,
    _background_threads: Vec<thread::JoinHandle<()>>,
    main_thread_id: thread::ThreadId,
}

impl LinuxDispatcher {
    pub(crate) fn new(main_sender: PriorityQueueCalloopSender<RunnableVariant>) -> Self {
        let (background_sender, timers, background_threads) =
            spawn_background_threads("Worker", "Timer", || {}, run_background_task);

        Self {
            main_sender,
            timers,
            background_sender,
            _background_threads: background_threads,
            main_thread_id: thread::current().id(),
        }
    }
}

impl Drop for LinuxDispatcher {
    fn drop(&mut self) {
        self.timers.close();
    }
}

impl PlatformDispatcher for LinuxDispatcher {
    fn is_main_thread(&self) -> bool {
        thread::current().id() == self.main_thread_id
    }

    fn dispatch(&self, runnable: RunnableVariant, priority: Priority) {
        self.background_sender
            .send(priority, runnable)
            .unwrap_or_else(|_| panic!("blocking sender returned without value"));
    }

    fn dispatch_on_main_thread(&self, runnable: RunnableVariant, priority: Priority) {
        self.main_sender
            .sender
            .send_or_forget(priority, runnable, || {
                self.main_sender.ping.0.ping();
                true
            });
    }

    fn dispatch_after(&self, duration: Duration, runnable: RunnableVariant) {
        self.timers.schedule_after(duration, runnable);
    }

    fn spawn_dedicated_thread(
        &self,
        name: String,
        priority: ThreadPriority,
        body: Box<dyn FnOnce() + Send>,
    ) -> anyhow::Result<()> {
        thread::Builder::new().name(name).spawn(move || {
            match priority {
                ThreadPriority::Normal
                | ThreadPriority::UserInteractive
                | ThreadPriority::Utility => {}
                ThreadPriority::High => set_high_thread_priority(),
            }
            body();
        })?;
        Ok(())
    }
}

// libc does not expose pthread_setschedparam on illumos.
#[cfg(target_os = "illumos")]
fn set_high_thread_priority() {}

#[cfg(not(target_os = "illumos"))]
fn set_high_thread_priority() {
    use std::mem::MaybeUninit;

    // SAFETY: All sched_param members are valid when initialized to zero.
    let mut param = unsafe { MaybeUninit::<libc::sched_param>::zeroed().assume_init() };
    param.sched_priority = 65;
    // SAFETY: The current thread is live and param is initialized for SCHED_FIFO.
    let result =
        unsafe { libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param) };
    if result != 0 {
        log::warn!(
            "failed to set realtime thread priority: {}",
            std::io::Error::from_raw_os_error(result)
        );
    }
}

struct PingOnDrop(calloop::ping::Ping);

impl Drop for PingOnDrop {
    fn drop(&mut self) {
        self.0.ping();
    }
}

pub(crate) struct PriorityQueueCalloopSender<T> {
    sender: WakeQueueSender<T>,
    // Dropped after `sender` so the receiver observes disconnection after the final ping.
    ping: PingOnDrop,
}

impl<T> PriorityQueueCalloopSender<T> {
    #[cfg(test)]
    fn send(&self, priority: Priority, item: T) -> Result<(), gpui::queue::SendError<T>> {
        self.sender.send(priority, item, || {
            self.ping.0.ping();
            true
        })
    }
}

pub(crate) struct PriorityQueueCalloopReceiver<T> {
    receiver: WakeQueueReceiver<T>,
    source: calloop::ping::PingSource,
}

impl<T> PriorityQueueCalloopReceiver<T> {
    pub(crate) fn new() -> (PriorityQueueCalloopSender<T>, Self) {
        let (ping, source) = calloop::ping::make_ping().expect("Failed to create a Ping.");
        let (sender, receiver) = WakeQueueReceiver::new();

        (
            PriorityQueueCalloopSender {
                sender,
                ping: PingOnDrop(ping),
            },
            Self { receiver, source },
        )
    }
}

use calloop::channel::Event;

#[derive(Debug)]
pub(crate) struct ChannelError(calloop::ping::PingError);

impl std::fmt::Display for ChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for ChannelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

impl<T> calloop::EventSource for PriorityQueueCalloopReceiver<T> {
    type Event = Event<T>;
    type Metadata = ();
    type Ret = ();
    type Error = ChannelError;

    fn process_events<F>(
        &mut self,
        readiness: calloop::Readiness,
        token: calloop::Token,
        mut callback: F,
    ) -> Result<calloop::PostAction, Self::Error>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        let mut disconnected = false;

        let action = self
            .source
            .process_events(readiness, token, |(), &mut ()| {
                loop {
                    match self.receiver.try_pop_or_disarm(|| {}) {
                        Ok(Some(runnable)) => callback(Event::Msg(runnable), &mut ()),
                        Ok(None) => break,
                        Err(_) => {
                            disconnected = true;
                            callback(Event::Closed, &mut ());
                            break;
                        }
                    }
                }
            })
            .map_err(ChannelError)?;

        if disconnected {
            Ok(PostAction::Remove)
        } else {
            Ok(action)
        }
    }

    fn register(
        &mut self,
        poll: &mut calloop::Poll,
        token_factory: &mut calloop::TokenFactory,
    ) -> calloop::Result<()> {
        self.source.register(poll, token_factory)
    }

    fn reregister(
        &mut self,
        poll: &mut calloop::Poll,
        token_factory: &mut calloop::TokenFactory,
    ) -> calloop::Result<()> {
        self.source.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut calloop::Poll) -> calloop::Result<()> {
        self.source.unregister(poll)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        time::Instant,
    };

    /// Hands the runnables of spawned tasks to the test.
    struct Capture(mpsc::Sender<RunnableVariant>);

    impl PlatformDispatcher for Capture {
        fn is_main_thread(&self) -> bool {
            true
        }
        fn dispatch(&self, runnable: RunnableVariant, _: Priority) {
            self.0.send(runnable).unwrap();
        }
        fn dispatch_on_main_thread(&self, _: RunnableVariant, _: Priority) {
            unreachable!()
        }
        fn dispatch_after(&self, _: Duration, _: RunnableVariant) {
            unreachable!()
        }
        fn spawn_dedicated_thread(
            &self,
            _: String,
            _: ThreadPriority,
            _: Box<dyn FnOnce() + Send>,
        ) -> anyhow::Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn timers_wake_in_deadline_order_and_stop_on_drop() {
        let (capture, tasks) = mpsc::channel();
        let executor =
            gpui::ForegroundExecutor::new(Arc::new(Capture(capture))).background_executor();
        let (tx, rx) = mpsc::channel();
        let task = |id| {
            let tx = tx.clone();
            executor.spawn(async move { tx.send(id).unwrap() }).detach();
            tasks.recv().unwrap()
        };
        let (sender, _receiver) = PriorityQueueCalloopReceiver::new();
        let mut dispatcher = LinuxDispatcher::new(sender);
        dispatcher.dispatch_after(Duration::from_secs(60), task(4));
        dispatcher.dispatch_after(Duration::MAX, task(5));
        dispatcher.dispatch_after(Duration::ZERO, task(0));
        let timeout = Duration::from_secs(5);
        assert_eq!(rx.recv_timeout(timeout).unwrap(), 0);
        thread::sleep(Duration::from_millis(10));

        let due = Instant::now() + Duration::from_millis(50);
        dispatcher.timers.schedule_at(Some(due), task(2));
        dispatcher.timers.schedule_at(Some(due), task(3));
        dispatcher.dispatch_after(Duration::ZERO, task(1));
        for id in 1..=3 {
            assert_eq!(rx.recv_timeout(timeout).unwrap(), id);
        }

        let timer = dispatcher._background_threads.pop().unwrap();
        drop(dispatcher);
        drop(tx);
        assert_eq!(
            rx.recv_timeout(timeout),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        timer.join().unwrap();
    }

    #[test]
    fn a_panic_in_a_background_task_ends_the_process() {
        use std::os::unix::process::ExitStatusExt as _;

        const PLACE: &str = "GPUI_TEST_PANICKING_THREAD";
        const NAME: &str =
            "linux::dispatcher::tests::a_panic_in_a_background_task_ends_the_process";

        if let Ok(place) = std::env::var(PLACE) {
            run_panicking_task(&place);
            return;
        }
        for place in ["worker", "timer"] {
            #[allow(clippy::disallowed_methods, reason = "a test that waits for its child")]
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env(PLACE, place)
                .status()
                .unwrap();
            assert_eq!(status.signal(), Some(libc::SIGABRT), "{place}: {status}");
        }
    }

    fn run_panicking_task(place: &str) {
        let (sender, _receiver) = PriorityQueueCalloopReceiver::new();
        let dispatcher = LinuxDispatcher::new(sender);
        let (capture, tasks) = mpsc::channel();
        gpui::ForegroundExecutor::new(Arc::new(Capture(capture)))
            .background_executor()
            .spawn(async { panic!("expected") })
            .detach();
        let runnable = tasks.recv().unwrap();
        match place {
            "worker" => dispatcher.dispatch(runnable, Priority::Medium),
            "timer" => dispatcher.dispatch_after(Duration::ZERO, runnable),
            place => unreachable!("{place}"),
        }
        // The panic ends the process during this wait. Without that, the child exits normally.
        let (_open, never) = mpsc::channel::<()>();
        never.recv_timeout(Duration::from_secs(10)).unwrap_err();
    }

    struct CountingSource<S> {
        inner: S,
        process_calls: Arc<AtomicUsize>,
    }

    impl<S: calloop::EventSource> calloop::EventSource for CountingSource<S> {
        type Event = S::Event;
        type Metadata = S::Metadata;
        type Ret = S::Ret;
        type Error = S::Error;

        fn process_events<F>(
            &mut self,
            readiness: calloop::Readiness,
            token: calloop::Token,
            callback: F,
        ) -> Result<PostAction, Self::Error>
        where
            F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
        {
            self.process_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.process_events(readiness, token, callback)
        }

        fn register(
            &mut self,
            poll: &mut calloop::Poll,
            token_factory: &mut calloop::TokenFactory,
        ) -> calloop::Result<()> {
            self.inner.register(poll, token_factory)
        }

        fn reregister(
            &mut self,
            poll: &mut calloop::Poll,
            token_factory: &mut calloop::TokenFactory,
        ) -> calloop::Result<()> {
            self.inner.reregister(poll, token_factory)
        }

        fn unregister(&mut self, poll: &mut calloop::Poll) -> calloop::Result<()> {
            self.inner.unregister(poll)
        }
    }

    #[test]
    fn calloop_works() {
        let mut event_loop = calloop::EventLoop::try_new().unwrap();
        let handle = event_loop.handle();

        let (tx, rx) = PriorityQueueCalloopReceiver::new();

        struct Data {
            got_msg: bool,
            got_closed: bool,
        }

        let mut data = Data {
            got_msg: false,
            got_closed: false,
        };

        let _channel_token = handle
            .insert_source(rx, move |evt, &mut (), data: &mut Data| match evt {
                Event::Msg(()) => {
                    data.got_msg = true;
                }

                Event::Closed => {
                    data.got_closed = true;
                }
            })
            .unwrap();

        // nothing is sent, nothing is received
        event_loop
            .dispatch(Some(::std::time::Duration::ZERO), &mut data)
            .unwrap();

        assert!(!data.got_msg);
        assert!(!data.got_closed);
        // a message is send

        tx.send(Priority::Medium, ()).unwrap();
        event_loop
            .dispatch(Some(::std::time::Duration::ZERO), &mut data)
            .unwrap();

        assert!(data.got_msg);
        assert!(!data.got_closed);

        // the sender is dropped
        drop(tx);
        event_loop
            .dispatch(Some(::std::time::Duration::ZERO), &mut data)
            .unwrap();

        assert!(data.got_msg);
        assert!(data.got_closed);
    }

    #[test]
    fn calloop_drains_burst_with_per_priority_fifo_and_no_spurious_rewake() {
        let mut event_loop = calloop::EventLoop::try_new().unwrap();
        let (tx, rx) = PriorityQueueCalloopReceiver::<(usize, usize)>::new();
        let process_calls = Arc::new(AtomicUsize::new(0));
        let source = CountingSource {
            inner: rx,
            process_calls: Arc::clone(&process_calls),
        };

        struct State {
            per_priority: [Vec<usize>; 3],
            total: usize,
            closed: bool,
        }

        event_loop
            .handle()
            .insert_source(source, |evt, &mut (), state: &mut State| match evt {
                Event::Msg((bucket, seq)) => {
                    state.per_priority[bucket].push(seq);
                    state.total += 1;
                }
                Event::Closed => state.closed = true,
            })
            .unwrap();

        let mut state = State {
            per_priority: [Vec::new(), Vec::new(), Vec::new()],
            total: 0,
            closed: false,
        };
        let mut next_seq = [0usize; 3];
        for i in 0..64 {
            let (bucket, priority) = match i % 3 {
                0 => (0, Priority::High),
                1 => (1, Priority::Medium),
                _ => (2, Priority::Low),
            };
            let seq = next_seq[bucket];
            next_seq[bucket] += 1;
            tx.send(priority, (bucket, seq)).unwrap();
        }

        event_loop
            .dispatch(Some(Duration::ZERO), &mut state)
            .unwrap();
        assert_eq!(state.total, 64);
        assert!(!state.closed);
        assert_eq!(process_calls.load(Ordering::Relaxed), 1);

        // A follow-up dispatch with no new sends must not wake the source again.
        event_loop
            .dispatch(Some(Duration::ZERO), &mut state)
            .unwrap();
        assert_eq!(process_calls.load(Ordering::Relaxed), 1);

        // Sending again after idle arms a fresh wake and preserves per-priority FIFO.
        for (bucket, priority) in [
            (0, Priority::High),
            (1, Priority::Medium),
            (2, Priority::Low),
        ] {
            let seq = next_seq[bucket];
            next_seq[bucket] += 1;
            tx.send(priority, (bucket, seq)).unwrap();
        }
        event_loop
            .dispatch(Some(Duration::ZERO), &mut state)
            .unwrap();
        assert_eq!(state.total, 67);
        assert_eq!(process_calls.load(Ordering::Relaxed), 2);

        event_loop
            .dispatch(Some(Duration::ZERO), &mut state)
            .unwrap();
        assert_eq!(process_calls.load(Ordering::Relaxed), 2);

        for bucket in 0..3 {
            let expected: Vec<usize> = (0..next_seq[bucket]).collect();
            assert_eq!(state.per_priority[bucket], expected);
        }

        drop(tx);
        event_loop
            .dispatch(Some(Duration::ZERO), &mut state)
            .unwrap();
        assert!(state.closed);
    }

    #[test]
    fn calloop_delivers_concurrent_sends_without_lost_wakeups() {
        const THREADS: usize = 4;
        const PER_THREAD: usize = 500;
        const TOTAL: usize = THREADS * PER_THREAD;

        let mut event_loop = calloop::EventLoop::try_new().unwrap();
        let (tx, rx) = PriorityQueueCalloopReceiver::<(usize, usize, usize, usize)>::new();
        let tx = Arc::new(tx);

        struct State {
            count: usize,
            sum: usize,
            next_seq: [[usize; 3]; THREADS],
            closed: bool,
        }

        let mut state = State {
            count: 0,
            sum: 0,
            next_seq: [[0; 3]; THREADS],
            closed: false,
        };
        event_loop
            .handle()
            .insert_source(rx, |evt, &mut (), state: &mut State| match evt {
                Event::Msg((tid, bucket, seq, val)) => {
                    assert_eq!(seq, state.next_seq[tid][bucket]);
                    state.next_seq[tid][bucket] += 1;
                    state.count += 1;
                    state.sum += val;
                }
                Event::Closed => state.closed = true,
            })
            .unwrap();

        let workers = (0..THREADS)
            .map(|tid| {
                let tx = Arc::clone(&tx);
                thread::spawn(move || {
                    let mut next_seq = [0usize; 3];
                    for i in 0..PER_THREAD {
                        let val = tid * PER_THREAD + i;
                        let (bucket, priority) = match i % 3 {
                            0 => (0, Priority::High),
                            1 => (1, Priority::Medium),
                            _ => (2, Priority::Low),
                        };
                        let seq = next_seq[bucket];
                        next_seq[bucket] += 1;
                        tx.send(priority, (tid, bucket, seq, val)).unwrap();
                    }
                })
            })
            .collect::<Vec<_>>();

        // Keep `tx` alive until all messages arrive so `Drop::drop` cannot mask a lost wakeup.
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.count < TOTAL && Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            event_loop
                .dispatch(Some(remaining.min(Duration::from_secs(2))), &mut state)
                .unwrap();
        }
        for worker in workers {
            worker.join().unwrap();
        }

        assert_eq!(
            state.count, TOTAL,
            "all messages must be delivered before sender drop"
        );
        assert_eq!(state.sum, TOTAL * (TOTAL - 1) / 2);
        assert!(!state.closed);

        drop(tx);
        event_loop
            .dispatch(Some(Duration::from_millis(100)), &mut state)
            .unwrap();
        assert!(
            state.closed,
            "receiver must observe closure after all senders drop"
        );
    }
}
