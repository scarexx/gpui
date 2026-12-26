//! Touch gesture recognition vocabulary.
//!
//! GPUI recognizes gestures from raw [`TouchEvent`](crate::TouchEvent)s using
//! a portable recognizer. Taps synthesize mouse presses and releases so
//! existing click listeners and text selection work on mobile. Pans produce
//! [`ScrollEvent`](crate::ScrollEvent)s, including post-release
//! momentum. Long presses and touch drags can be claimed by element listeners.
//! Two fingers produce [`PinchEvent`](crate::PinchEvent)s.

use std::collections::VecDeque;
use std::mem;
use std::time::Duration;

use gpui_scheduler::Instant;
use smallvec::SmallVec;

use crate::{
    Axis, IsZero, LongPressEvent, Modifiers, MouseButton, MouseDownEvent, MouseUpEvent, PinchEvent,
    Pixels, Point, Radians, ScrollDelta, ScrollEvent, ScrollSource, TouchDragEvent, TouchEvent,
    TouchId, TouchPhase, point, px, radians,
};

pub(crate) const SCROLL_EVENT_SEPARATION: Duration = Duration::from_millis(28);

fn dominant_axis(delta: Point<Pixels>) -> Axis {
    if delta.x.abs() <= delta.y.abs() {
        Axis::Vertical
    } else {
        Axis::Horizontal
    }
}

fn lock_delta_to_axis(delta: &mut Point<Pixels>, axis: Axis) {
    match axis {
        Axis::Vertical => delta.x = Pixels::ZERO,
        Axis::Horizontal => delta.y = Pixels::ZERO,
    }
}

fn movements_oppose(left: Point<Pixels>, right: Point<Pixels>) -> bool {
    f32::from(left.x) * f32::from(right.x) + f32::from(left.y) * f32::from(right.y) < 0.
}

/// What is left of `movement` once `slop` is taken off it, keeping its sign:
/// zero while the movement is within the slop.
fn beyond_slop(movement: Pixels, slop: Pixels) -> Pixels {
    let beyond = f32::from(movement.abs()) - f32::from(slop);
    if beyond > 0. {
        px(beyond * movement.signum())
    } else {
        Pixels::ZERO
    }
}

/// Tracks the dominant axis across the events in a scroll gesture.
#[derive(Clone, Copy, Debug, Default)]
pub struct OngoingScroll {
    last_event: Option<Instant>,
    axis: Option<Axis>,
}

impl OngoingScroll {
    /// Filters the given delta to the dominant axis of the current scroll gesture.
    ///
    /// Gestures are delimited by their touch phase when available, with a timeout
    /// fallback for platforms that only emit [`TouchPhase::Moved`].
    pub fn filter(&mut self, delta: &mut Point<Pixels>, touch_phase: TouchPhase) {
        self.filter_at(delta, touch_phase, Instant::now())
    }

    /// Like [`Self::filter`], with the time of the event.
    pub(crate) fn filter_at(
        &mut self,
        delta: &mut Point<Pixels>,
        touch_phase: TouchPhase,
        now: Instant,
    ) {
        const UNLOCK_PERCENT: f32 = 1.9;
        const UNLOCK_LOWER_BOUND: Pixels = px(6.);

        let ends_gesture = matches!(touch_phase, TouchPhase::Ended | TouchPhase::Cancelled);
        let x = delta.x.abs();
        let y = delta.y.abs();
        if x.is_zero() && y.is_zero() {
            if touch_phase == TouchPhase::Started || ends_gesture {
                self.last_event = None;
                self.axis = None;
            }
            return;
        }

        let starts_new_gesture = touch_phase == TouchPhase::Started
            || self
                .last_event
                .is_none_or(|last_event| now.duration_since(last_event) >= SCROLL_EVENT_SEPARATION);
        let mut axis = self.axis;
        if starts_new_gesture {
            axis = Some(dominant_axis(*delta));
        } else if x.max(y) >= UNLOCK_LOWER_BOUND {
            match axis {
                Some(Axis::Vertical) if x > y && x >= y * UNLOCK_PERCENT => {
                    axis = None;
                }
                Some(Axis::Horizontal) if y > x && y >= x * UNLOCK_PERCENT => {
                    axis = None;
                }
                _ => {}
            }
        }

        if let Some(axis) = axis {
            lock_delta_to_axis(delta, axis);
        }
        if ends_gesture {
            self.last_event = None;
            self.axis = None;
        } else {
            self.last_event = Some(now);
            self.axis = axis;
        }
    }
}

/// A trackpad gesture, which scrolls the place where it started until its momentum ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScrollGesture {
    pub(crate) position: Point<Pixels>,
    last_event: Instant,
    lifted: bool,
}

impl ScrollGesture {
    const MAX_PAUSE: Duration = Duration::from_millis(250);

    /// Returns the gesture that `event` is part of, given that of the previous event. There is none
    /// for wheels and for devices that don't report where a gesture starts.
    pub(crate) fn follow(
        previous: Option<Self>,
        event: &ScrollEvent,
        now: Instant,
    ) -> Option<Self> {
        let mut gesture = if event.touch_phase == TouchPhase::Started {
            Self {
                position: event.position,
                last_event: now,
                lifted: false,
            }
        } else {
            previous.filter(|_| event.delta.precise())?
        };
        if now.duration_since(gesture.last_event) >= Self::MAX_PAUSE {
            // Momentum follows the lift at once, so this event is from another device.
            if gesture.lifted {
                return None;
            }
            // Fingers that rested, or whose lift got lost, start over where the pointer is.
            gesture.position = event.position;
        }
        gesture.last_event = now;
        gesture.lifted |= matches!(event.touch_phase, TouchPhase::Ended | TouchPhase::Cancelled);
        Some(gesture)
    }
}

/// Feel constants consumed by gesture recognizers. Provided on a best-effort
/// basis, depending on each platform's support, defaulting to GPUI's own
/// (iOS flavored) values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GestureTuning {
    /// Distance a touch may travel before it stops being a potential tap and
    /// becomes a pan/drag. A pan's first scroll step holds this distance back.
    pub touch_slop: Pixels,
    /// Maximum interval between taps for them to accumulate a tap count.
    pub multi_tap_interval: Duration,
    /// Maximum distance between taps for them to accumulate a tap count.
    pub multi_tap_slop: Pixels,
    /// How long a touch must remain within [`Self::touch_slop`] to be
    /// recognized as a long press.
    pub long_press_duration: Duration,
    /// How scroll momentum decelerates after a fling.
    pub scroll_physics: ScrollPhysics,
    /// Minimum release velocity, in pixels per second, required to start
    /// scroll momentum.
    pub min_fling_velocity: f32,
}

impl Default for GestureTuning {
    fn default() -> Self {
        Self {
            touch_slop: px(8.),
            multi_tap_interval: Duration::from_millis(400),
            multi_tap_slop: px(16.),
            long_press_duration: Duration::from_millis(500),
            scroll_physics: ScrollPhysics::ios(),
            min_fling_velocity: 50.,
        }
    }
}

/// How free scrolling decelerates after a fling.
///
/// This models deceleration only. Boundary behavior — bouncing, edge glow,
/// clamping — is the scroll container's policy: the container is the one that
/// knows its extents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScrollPhysics {
    /// Exponential velocity decay, the `UIScrollView` model:
    /// `velocity(t) = v₀ · decay_per_msᵐˢ`.
    Exponential {
        /// Per-millisecond velocity decay factor. `UIScrollView`'s normal
        /// deceleration rate is `0.998`.
        decay_per_ms: f32,
    },
    /// The friction spline of Android's `OverScroller`: fling duration and
    /// distance follow a logarithmic deceleration law, and progress along
    /// the fling follows a cubic-Bezier ease-out curve. Transcribed from
    /// AOSP's `SplineOverScroller` (Apache-2.0).
    FrictionSpline {
        /// The scroll friction coefficient;
        /// `ViewConfiguration.getScrollFriction()` is `0.015` on Android.
        friction: f32,
        /// Pixels per physical inch of the display, in the coordinate space
        /// the fling runs in. Android folds display density into its
        /// deceleration coefficient, so the same finger speed flings
        /// further in pixels on a denser screen.
        pixels_per_inch: f32,
    },
}

impl ScrollPhysics {
    /// iOS scroll feel: `UIScrollView`'s normal deceleration rate.
    pub fn ios() -> Self {
        Self::Exponential {
            decay_per_ms: 0.998,
        }
    }

    /// Android scroll feel: `OverScroller` with stock friction, at Android's
    /// nominal density of 160 density-independent pixels per inch — the
    /// right pairing when fling distances are in logical pixels. Platforms
    /// that fling in physical pixels, or know the display's true density in
    /// their logical space, should construct
    /// [`ScrollPhysics::FrictionSpline`] directly.
    pub fn android() -> Self {
        Self::FrictionSpline {
            friction: 0.015,
            pixels_per_inch: 160.,
        }
    }

    /// How long a fling released at `speed` pixels per second coasts before
    /// it stops.
    fn fling_duration(self, speed: f32) -> Duration {
        match self {
            Self::Exponential { decay_per_ms } => {
                if speed <= MOMENTUM_STOP_VELOCITY {
                    return Duration::ZERO;
                }
                let milliseconds = (MOMENTUM_STOP_VELOCITY / speed).ln() / decay_per_ms.ln();
                Duration::try_from_secs_f32(milliseconds / 1000.).unwrap_or(Duration::ZERO)
            }
            Self::FrictionSpline {
                friction,
                pixels_per_inch,
            } => {
                if speed <= 0. {
                    return Duration::ZERO;
                }
                let deceleration = friction_spline::deceleration(speed, friction, pixels_per_inch);
                let seconds = (deceleration / (friction_spline::deceleration_rate() - 1.)).exp();
                Duration::try_from_secs_f64(seconds).unwrap_or(Duration::ZERO)
            }
        }
    }

    /// Distance traveled `elapsed` into a fling released at `speed` pixels
    /// per second, in pixels along the fling direction. Evaluated in closed
    /// form so the trajectory is independent of tick timing.
    fn fling_distance(self, speed: f32, elapsed: Duration) -> f32 {
        let duration = self.fling_duration(speed);
        if duration.is_zero() {
            return 0.;
        }
        let elapsed = elapsed.min(duration);
        match self {
            Self::Exponential { decay_per_ms } => {
                // ∫₀ᵗ v₀·kᵐˢ dms, with speed converted to pixels per
                // millisecond.
                let milliseconds = elapsed.as_secs_f32() * 1000.;
                (speed / 1000.) * (decay_per_ms.powf(milliseconds) - 1.) / decay_per_ms.ln()
            }
            Self::FrictionSpline {
                friction,
                pixels_per_inch,
            } => {
                let deceleration = friction_spline::deceleration(speed, friction, pixels_per_inch);
                let rate = friction_spline::deceleration_rate();
                let total_distance = friction as f64
                    * friction_spline::physical_coefficient(pixels_per_inch)
                    * (rate / (rate - 1.) * deceleration).exp();
                let progress = elapsed.as_secs_f64() / duration.as_secs_f64();
                total_distance as f32 * friction_spline::distance_coefficient(progress as f32)
            }
        }
    }
}

/// The fling model of Android's `OverScroller.SplineOverScroller`,
/// transcribed from AOSP (Apache-2.0). `SPLINE_TIME`, which AOSP uses for
/// programmatic scroll animations rather than flings, is intentionally not
/// transcribed.
mod friction_spline {
    use std::sync::LazyLock;

    const NB_SAMPLES: usize = 100;
    const INFLEXION: f32 = 0.35;
    const START_TENSION: f32 = 0.5;
    const END_TENSION: f32 = 1.0;
    const P1: f32 = START_TENSION * INFLEXION;
    const P2: f32 = 1.0 - END_TENSION * (1.0 - INFLEXION);

    /// Android's `DECELERATION_RATE`: `ln(0.78) / ln(0.9)`.
    pub(super) fn deceleration_rate() -> f64 {
        0.78f64.ln() / 0.9f64.ln()
    }

    /// `SPLINE_POSITION` from AOSP's static initializer: fractional fling
    /// distance sampled at 100 evenly spaced fractions of the fling
    /// duration, from a cubic Bezier with control points shaped by
    /// `INFLEXION` and the start/end tensions.
    static SPLINE_POSITION: LazyLock<[f32; NB_SAMPLES + 1]> = LazyLock::new(|| {
        let mut spline_position = [0f32; NB_SAMPLES + 1];
        let mut x_min = 0f32;
        for (i, sample) in spline_position.iter_mut().take(NB_SAMPLES).enumerate() {
            let alpha = i as f32 / NB_SAMPLES as f32;
            let mut x_max = 1f32;
            let (x, coefficient) = loop {
                let x = x_min + (x_max - x_min) / 2.;
                let coefficient = 3. * x * (1. - x);
                let time = coefficient * ((1. - x) * P1 + x * P2) + x * x * x;
                if (time - alpha).abs() < 1e-5 {
                    break (x, coefficient);
                }
                if time > alpha {
                    x_max = x;
                } else {
                    x_min = x;
                }
            };
            *sample = coefficient * ((1. - x) * START_TENSION + x) + x * x * x;
        }
        spline_position[NB_SAMPLES] = 1.;
        spline_position
    });

    /// `SensorManager.GRAVITY_EARTH · 39.37 in/m · ppi · 0.84`, AOSP's
    /// `mPhysicalCoeff`: gravity expressed in pixels, times an empirical
    /// "look and feel" tuning factor.
    pub(super) fn physical_coefficient(pixels_per_inch: f32) -> f64 {
        9.80665 * 39.37 * pixels_per_inch as f64 * 0.84
    }

    /// AOSP's `getSplineDeceleration`.
    pub(super) fn deceleration(speed: f32, friction: f32, pixels_per_inch: f32) -> f64 {
        (INFLEXION as f64 * speed as f64
            / (friction as f64 * physical_coefficient(pixels_per_inch)))
        .ln()
    }

    /// Fraction of the total fling distance covered at fraction `time` of
    /// the fling duration: table lookup plus linear interpolation, as in
    /// `SplineOverScroller.update`.
    pub(super) fn distance_coefficient(time: f32) -> f32 {
        if time >= 1. {
            return 1.;
        }
        let index = ((NB_SAMPLES as f32 * time) as usize).min(NB_SAMPLES - 1);
        let time_lower = index as f32 / NB_SAMPLES as f32;
        let time_upper = (index + 1) as f32 / NB_SAMPLES as f32;
        let distance_lower = SPLINE_POSITION[index];
        let distance_upper = SPLINE_POSITION[index + 1];
        let velocity_coefficient = (distance_upper - distance_lower) / (time_upper - time_lower);
        distance_lower + (time - time_lower) * velocity_coefficient
    }

    #[cfg(test)]
    pub(super) fn bezier_time_and_position(parameter: f32) -> (f32, f32) {
        let coefficient = 3. * parameter * (1. - parameter);
        let cubed = parameter * parameter * parameter;
        (
            coefficient * ((1. - parameter) * P1 + parameter * P2) + cubed,
            coefficient * ((1. - parameter) * START_TENSION + parameter) + cubed,
        )
    }

    #[cfg(test)]
    pub(super) fn spline_position_samples() -> &'static [f32; NB_SAMPLES + 1] {
        &SPLINE_POSITION
    }
}

/// The set of gesture kinds that participate in recognition.
///
/// Used by [`PlatformGestures::native_recognizers`] to declare which gestures
/// the platform recognizes natively rather than leaving to gpui core's
/// portable recognizers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GestureKinds {
    /// Tap (and multi-tap), synthesized as mouse presses by the portable recognizer.
    pub tap: bool,
    /// Long press, surfaced as [`LongPressEvent`].
    pub long_press: bool,
    /// Pan/scroll (including fling momentum), surfaced as
    /// [`ScrollEvent`](crate::ScrollEvent)s.
    pub pan: bool,
    /// Pinch to zoom, surfaced as [`PinchEvent`](crate::PinchEvent)s.
    pub pinch: bool,
}

impl GestureKinds {
    /// No gestures; gpui core's portable recognizers handle everything.
    pub const NONE: Self = Self {
        tap: false,
        long_press: false,
        pan: false,
        pinch: false,
    };

    /// All gesture kinds.
    pub const ALL: Self = Self {
        tap: true,
        long_press: true,
        pan: true,
        pinch: true,
    };
}

/// Platform gesture recognition services.
///
/// If your mobile platform supports native gesture recognition, use this
/// to share it with GPUI.
pub trait PlatformGestures {
    /// Feel constants for the portable recognizers on this platform.
    fn tuning(&self) -> GestureTuning {
        GestureTuning::default()
    }

    /// The gesture kinds this platform recognizes natively.
    fn native_recognizers(&self) -> GestureKinds {
        GestureKinds::NONE
    }
}

/// A no-op [`PlatformGestures`] implementation: no native recognizers and
/// default tuning. Suitable for desktop platforms and tests.
pub struct NullPlatformGestures;

impl PlatformGestures for NullPlatformGestures {}

/// Ceiling on recognized fling velocity, in pixels per second (matches
/// Flutter's `kMaxFlingVelocity`).
const MAX_FLING_VELOCITY: f32 = 8000.;

/// Momentum below this speed, in pixels per second, is imperceptible. The
/// exponential model, which never mathematically stops, treats reaching this
/// speed as the end of the fling. (The friction spline has a finite duration
/// of its own.)
const MOMENTUM_STOP_VELOCITY: f32 = 10.;

/// How many steps of at least [`MOMENTUM_REAL_STEP`] pixels in a row may move
/// nothing before a fling ends. The content under it is then at its end.
const MOMENTUM_IDLE_STEPS: u32 = 3;

/// A momentum step shorter than this, in pixels, says nothing about whether
/// the content can move: it is the curve's tail, or an overshoot that the
/// curve holds back until it catches up.
const MOMENTUM_REAL_STEP: f32 = 1.;

/// How far back the release-velocity estimate looks. Samples older than this
/// reflect an earlier part of the gesture, not the speed at release.
const VELOCITY_WINDOW: Duration = Duration::from_millis(100);

/// A pause between samples longer than this means the finger stopped:
/// anything before the pause describes an earlier motion, not the release
/// (Flutter's `kAssumePointerMoveStoppedMilliseconds`). Touch hardware
/// reports movement every 8–16ms while the finger is in motion.
const VELOCITY_ASSUME_STOPPED_GAP: Duration = Duration::from_millis(40);

/// Samples that together cover less time than this give no speed. Touch hardware
/// does not report this often, so the step between them is a correction of the
/// position, not motion.
const VELOCITY_MIN_SPAN: Duration = Duration::from_millis(1);

const VELOCITY_MAX_SAMPLES: usize = 20;

/// Fingers closer than this, in pixels, count as this far apart, so that a pinch cannot
/// zoom without bounds when they meet. They don't turn either: so close together, a small
/// movement looks like a large angle.
const MIN_PINCH_DISTANCE: f64 = 8.;

/// The portable recognizer behind raw touch input: it watches the
/// [`TouchEvent`] stream and resolves one touch into either a tap or a pan,
/// following the competition model described in the module docs. A second
/// touch cancels what the first one has begun, and the two pinch until one of
/// them lifts; further touches are ignored meanwhile. Pans continue into
/// post-release momentum when the touch lifts at speed; the window drives that
/// phase through [`Self::tick_momentum_at`].
///
/// Taps are currently surfaced as synthesized mouse presses rather than
/// [`ClickEvent::Touch`](crate::ClickEvent), which keeps every existing
/// mouse-driven behavior (click listeners, caret placement, double-tap
/// selection) working before elements grow a direct tap-delivery path.
pub(crate) struct TouchGestureRecognizer {
    tuning: GestureTuning,
    state: TouchGestureState,
    momentum: Option<Momentum>,
    last_tap: Option<CompletedTap>,
}

/// A semantic event recognized from raw touches, ready to dispatch through
/// the window's existing input paths.
#[derive(Debug)]
pub(crate) enum RecognizedTouchGesture {
    /// One step of a pan (or of its post-release momentum), delivered to
    /// scroll listeners at the pan's starting position.
    Scroll(ScrollEvent),
    /// A recognized tap, delivered as a synthesized mouse press and release.
    Tap {
        down: MouseDownEvent,
        up: MouseUpEvent,
    },
    TouchDrag(TouchDragEvent),
    LongPress(LongPressEvent),
    /// One step of a pinch, delivered to the listeners at the middle point
    /// where it started.
    Pinch {
        start_position: Point<Pixels>,
        event: PinchEvent,
    },
}

enum TouchGestureState {
    Idle,
    /// The touch is still within `touch_slop` of where it started: it can
    /// still resolve into either a tap or a pan.
    Pending {
        touch: ActiveTouch,
        deadline: Instant,
        long_press_offered: bool,
        touch_drag_offered: bool,
    },
    /// The touch exceeded `touch_slop`: it is a pan until it ends, and its
    /// movement flows out as scroll events.
    Panning {
        touch: ActiveTouch,
        axis: Axis,
    },
    /// The touch caught a fling: it is a pan from its first pixel, and can
    /// never be a tap, but its axis is its own — decided by its first
    /// movement, not inherited from the fling it stopped.
    Caught(ActiveTouch),
    LongPressing(ActiveTouch),
    TouchDragging(ActiveTouch),
    Pinching(Pinch),
    /// The touch is left over from a pinch: it does nothing until it lifts or
    /// pinches again with another one.
    Resting(PinchTouch),
}

#[derive(Clone, Copy)]
struct PinchTouch {
    id: TouchId,
    position: Point<Pixels>,
}

struct Pinch {
    touches: [PinchTouch; 2],
    start_position: Point<Pixels>,
}

impl Pinch {
    fn new(touches: [PinchTouch; 2]) -> Self {
        Self {
            touches,
            start_position: Self::midpoint(touches),
        }
    }

    fn midpoint([first, second]: [PinchTouch; 2]) -> Point<Pixels> {
        (first.position + second.position) / 2.
    }

    /// The way from the first touch to the second.
    fn span(&self) -> Point<Pixels> {
        let [first, second] = self.touches;
        second.position - first.position
    }

    /// The zoom and the turn that take the touches from one span to another.
    fn change(from: Point<Pixels>, to: Point<Pixels>) -> (f32, Radians) {
        let [from_distance, to_distance] =
            [from, to].map(|span| span.magnitude().max(MIN_PINCH_DISTANCE));
        let rotation = if from_distance.min(to_distance) > MIN_PINCH_DISTANCE {
            let [from, to] = [from, to].map(|span| span.map(f32::from));
            let sine = from.x * to.y - from.y * to.x;
            let cosine = from.x * to.x + from.y * to.y;
            radians(sine.atan2(cosine))
        } else {
            Radians::default()
        };
        ((to_distance / from_distance - 1.) as f32, rotation)
    }

    fn step(&self, delta: f32, rotation: Radians, phase: TouchPhase) -> RecognizedTouchGesture {
        RecognizedTouchGesture::Pinch {
            start_position: self.start_position,
            event: PinchEvent {
                position: Self::midpoint(self.touches),
                delta,
                rotation,
                modifiers: Modifiers::default(),
                phase,
            },
        }
    }

    /// Follows its two touches. Once one of them is gone, returns the other.
    fn handle_event(
        &mut self,
        event: &TouchEvent,
        recognized: &mut SmallVec<[RecognizedTouchGesture; 2]>,
    ) -> Option<PinchTouch> {
        let span = self.span();
        let [first, second] = &mut self.touches;
        let (touch, other) = if first.id == event.id {
            (first, *second)
        } else if second.id == event.id {
            (second, *first)
        } else {
            return None;
        };
        let moved = match event.phase {
            TouchPhase::Moved | TouchPhase::Ended => event.position != touch.position,
            TouchPhase::Started | TouchPhase::Cancelled => false,
        };
        if moved {
            touch.position = event.position;
            let (delta, rotation) = Self::change(span, self.span());
            recognized.push(self.step(delta, rotation, TouchPhase::Moved));
        }
        match event.phase {
            TouchPhase::Started | TouchPhase::Moved => None,
            TouchPhase::Ended | TouchPhase::Cancelled => {
                recognized.push(self.step(0., Radians::default(), event.phase));
                Some(other)
            }
        }
    }
}

struct ActiveTouch {
    id: TouchId,
    start_position: Point<Pixels>,
    /// The latest raw position reported for this touch.
    last_position: Point<Pixels>,
    /// The position pan output has scrolled to so far. While panning this
    /// may run ahead of the raw touch by the event's predicted position;
    /// the release event targets the raw position again, so the total
    /// scrolled distance always converges to the finger's actual travel,
    /// less the slop the first pan step holds back (see `beyond_slop`).
    emitted_position: Point<Pixels>,
    /// Retained across stationary samples so prediction corrections cannot
    /// reverse a pan when integer browser coordinates repeat.
    last_movement: Point<Pixels>,
    /// Samples at [`TouchEvent::timestamp`] when the platform reports it, at
    /// dispatch time otherwise.
    velocity_tracker: VelocityTracker,
}

struct CompletedTap {
    position: Point<Pixels>,
    time: Instant,
    count: usize,
}

/// One fling in progress. The trajectory is a closed-form curve of elapsed
/// time — each tick evaluates it and emits the increment — so the fling is
/// exactly frame-rate independent: a stalled frame simply resumes further
/// along the same curve.
struct Momentum {
    /// Where the pan started; synthesized scroll events keep hit-testing
    /// there so momentum stays with the container the gesture began on.
    position: Point<Pixels>,
    /// Unit vector of the release velocity.
    direction: Point<f32>,
    /// Release speed in pixels per second.
    speed: f32,
    started_at: Instant,
    duration: Duration,
    /// Distance already emitted along `direction`, in pixels.
    emitted_distance: f32,
    /// Whether the last nonzero step scrolled anything. Until the first
    /// such step, a touch catches the fling.
    moves_content: bool,
    /// How far the last step went, in pixels.
    last_step: f32,
    /// Steps in a row of at least [`MOMENTUM_REAL_STEP`] pixels that moved
    /// nothing, as the window reports them to [`TouchGestureRecognizer::end_idle_momentum`].
    idle_steps: u32,
}

impl TouchGestureRecognizer {
    pub(crate) fn new(tuning: GestureTuning) -> Self {
        Self {
            tuning,
            state: TouchGestureState::Idle,
            momentum: None,
            last_tap: None,
        }
    }

    #[cfg(test)]
    fn handle_event(&mut self, event: &TouchEvent) -> SmallVec<[RecognizedTouchGesture; 2]> {
        self.handle_event_at(event, Instant::now())
    }

    fn pan_axis(&self, displacement: Point<Pixels>) -> Option<Axis> {
        (displacement.magnitude() > f64::from(self.tuning.touch_slop))
            .then(|| dominant_axis(displacement))
    }

    pub(crate) fn handle_event_at(
        &mut self,
        event: &TouchEvent,
        now: Instant,
    ) -> SmallVec<[RecognizedTouchGesture; 2]> {
        // When the contact was sampled, for velocity estimation: the
        // platform's timestamp, clamped so a skewed clock cannot put a sample
        // in the future. The rest of the state machine (long-press deadlines,
        // tap timing, when momentum starts) runs on dispatch time.
        let sampled_at = event.timestamp.map_or(now, |timestamp| timestamp.min(now));
        let mut recognized = SmallVec::new();
        if let TouchGestureState::Pinching(pinch) = &mut self.state {
            if let Some(touch) = pinch.handle_event(event, &mut recognized) {
                self.state = TouchGestureState::Resting(touch);
            }
            return recognized;
        }
        match event.phase {
            TouchPhase::Started => {
                let caught_fling = if let Some(momentum) = self.momentum.take() {
                    recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                        momentum.position,
                        Point::default(),
                        TouchPhase::Ended,
                    )));
                    momentum.moves_content
                } else {
                    false
                };
                if matches!(self.state, TouchGestureState::Idle) {
                    let mut velocity_tracker = VelocityTracker::default();
                    velocity_tracker.push(sampled_at, event.position);
                    let touch = ActiveTouch {
                        id: event.id,
                        start_position: event.position,
                        last_position: event.position,
                        emitted_position: event.position,
                        last_movement: Point::default(),
                        velocity_tracker,
                    };
                    if caught_fling {
                        // A touch that catches a fling is a drag from the
                        // first pixel: waiting out the slop would freeze the
                        // content mid-scroll and then jump. It can also never
                        // be a tap; releasing it just leaves the content
                        // stopped, as on Android and iOS. Which way it pans
                        // is its own to decide: a finger that stops a
                        // sideways fling and moves up scrolls up.
                        recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                            touch.start_position,
                            Point::default(),
                            TouchPhase::Started,
                        )));
                        self.state = TouchGestureState::Caught(touch);
                    } else {
                        self.state = TouchGestureState::Pending {
                            touch,
                            deadline: now + self.tuning.long_press_duration,
                            long_press_offered: false,
                            touch_drag_offered: false,
                        };
                    }
                } else if let Some(first) = self.single_touch()
                    && first.id != event.id
                {
                    recognized.extend(self.cancel_touches(None));
                    let second = PinchTouch {
                        id: event.id,
                        position: event.position,
                    };
                    let pinch = Pinch::new([first, second]);
                    recognized.push(pinch.step(0., Radians::default(), TouchPhase::Started));
                    self.state = TouchGestureState::Pinching(pinch);
                }
            }
            TouchPhase::Moved => match mem::replace(&mut self.state, TouchGestureState::Idle) {
                TouchGestureState::Pending {
                    mut touch,
                    deadline,
                    long_press_offered,
                    touch_drag_offered,
                } if touch.id == event.id => {
                    touch.velocity_tracker.push(sampled_at, event.position);
                    touch.last_position = event.position;
                    let accumulated = event.position - touch.start_position;
                    if let Some(axis) = self.pan_axis(accumulated) {
                        let mut target = event.predicted_position.unwrap_or(event.position);
                        let mut delta = target - touch.start_position;
                        lock_delta_to_axis(&mut delta, axis);
                        touch.last_movement = accumulated;
                        lock_delta_to_axis(&mut touch.last_movement, axis);
                        if movements_oppose(delta, touch.last_movement) {
                            target = event.position;
                            delta = accumulated;
                            lock_delta_to_axis(&mut delta, axis);
                        }
                        touch.emitted_position = target;
                        self.last_tap = None;
                        // The first step carries only the movement beyond the
                        // slop, as Android's ScrollView and RecyclerView do, so
                        // the content does not jump by the slop when a drag
                        // starts. The finger stays a slop ahead of the content.
                        // Later steps are measured from `emitted_position`, so
                        // they are unchanged.
                        delta.x = beyond_slop(delta.x, self.tuning.touch_slop);
                        delta.y = beyond_slop(delta.y, self.tuning.touch_slop);
                        recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                            touch.start_position,
                            delta,
                            TouchPhase::Started,
                        )));
                        self.state = TouchGestureState::Panning { touch, axis };
                    } else {
                        self.state = TouchGestureState::Pending {
                            touch,
                            deadline,
                            long_press_offered,
                            touch_drag_offered,
                        };
                    }
                }
                TouchGestureState::Caught(mut touch) if touch.id == event.id => {
                    let accumulated = event.position - touch.start_position;
                    if accumulated == Point::default() {
                        touch.velocity_tracker.push(sampled_at, event.position);
                        self.state = TouchGestureState::Caught(touch);
                    } else {
                        // The first movement picks the axis; from here on this
                        // is an ordinary pan, so let the pan arm emit it.
                        let axis = dominant_axis(accumulated);
                        self.state = TouchGestureState::Panning { touch, axis };
                        return self.handle_event_at(event, now);
                    }
                }
                TouchGestureState::Panning { mut touch, axis } if touch.id == event.id => {
                    let mut raw_delta = event.position - touch.last_position;
                    lock_delta_to_axis(&mut raw_delta, axis);
                    if raw_delta != Point::default() {
                        touch.last_movement = raw_delta;
                    }
                    touch.velocity_tracker.push(sampled_at, event.position);
                    touch.last_position = event.position;
                    let mut target = event.predicted_position.unwrap_or(event.position);
                    let mut delta = target - touch.emitted_position;
                    lock_delta_to_axis(&mut delta, axis);
                    // Prediction error must not reverse content while the raw
                    // touch still advances. Fall back to the raw position so a
                    // real finger reversal remains responsive.
                    if movements_oppose(delta, touch.last_movement) {
                        target = event.position;
                        delta = target - touch.emitted_position;
                        lock_delta_to_axis(&mut delta, axis);
                        if movements_oppose(delta, touch.last_movement) {
                            target = touch.emitted_position;
                            delta = Point::default();
                        }
                    }
                    touch.emitted_position = target;
                    recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                        touch.start_position,
                        delta,
                        TouchPhase::Moved,
                    )));
                    self.state = TouchGestureState::Panning { touch, axis };
                }
                TouchGestureState::LongPressing(mut touch) if touch.id == event.id => {
                    touch.last_position = event.position;
                    recognized.push(RecognizedTouchGesture::LongPress(LongPressEvent {
                        phase: TouchPhase::Moved,
                        start_position: touch.start_position,
                        position: event.position,
                    }));
                    self.state = TouchGestureState::LongPressing(touch);
                }
                TouchGestureState::TouchDragging(mut touch) if touch.id == event.id => {
                    touch.last_position = event.position;
                    recognized.push(RecognizedTouchGesture::TouchDrag(TouchDragEvent {
                        phase: TouchPhase::Moved,
                        start_position: touch.start_position,
                        position: event.position,
                    }));
                    self.state = TouchGestureState::TouchDragging(touch);
                }
                TouchGestureState::Resting(mut touch) if touch.id == event.id => {
                    touch.position = event.position;
                    self.state = TouchGestureState::Resting(touch);
                }
                other @ (TouchGestureState::Idle
                | TouchGestureState::Pending { .. }
                | TouchGestureState::Panning { .. }
                | TouchGestureState::Caught(_)
                | TouchGestureState::LongPressing(_)
                | TouchGestureState::TouchDragging(_)
                | TouchGestureState::Pinching(_)
                | TouchGestureState::Resting(_)) => self.state = other,
            },
            TouchPhase::Ended => match mem::replace(&mut self.state, TouchGestureState::Idle) {
                TouchGestureState::Pending {
                    touch,
                    long_press_offered,
                    ..
                } if touch.id == event.id => {
                    let mut delta = event.position - touch.start_position;
                    if let Some(axis) = self.pan_axis(delta) {
                        lock_delta_to_axis(&mut delta, axis);
                        self.last_tap = None;
                        // As in the first step of a pan that a movement starts.
                        delta.x = beyond_slop(delta.x, self.tuning.touch_slop);
                        delta.y = beyond_slop(delta.y, self.tuning.touch_slop);
                        recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                            touch.start_position,
                            delta,
                            TouchPhase::Started,
                        )));
                        recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                            touch.start_position,
                            Point::default(),
                            TouchPhase::Ended,
                        )));
                        return recognized;
                    }
                    let button = if long_press_offered
                        && cfg!(any(
                            target_os = "linux",
                            target_os = "freebsd",
                            target_os = "windows"
                        )) {
                        MouseButton::Right
                    } else {
                        MouseButton::Left
                    };
                    let tap_count = match &self.last_tap {
                        Some(tap)
                            if button == MouseButton::Left
                                && now.duration_since(tap.time)
                                    <= self.tuning.multi_tap_interval
                                && (event.position - tap.position).magnitude()
                                    <= f64::from(self.tuning.multi_tap_slop) =>
                        {
                            tap.count + 1
                        }
                        _ => 1,
                    };
                    self.last_tap = (button == MouseButton::Left).then_some(CompletedTap {
                        position: event.position,
                        time: now,
                        count: tap_count,
                    });
                    recognized.push(RecognizedTouchGesture::Tap {
                        down: MouseDownEvent {
                            button,
                            position: event.position,
                            modifiers: Modifiers::default(),
                            click_count: tap_count,
                            first_mouse: false,
                        },
                        up: MouseUpEvent {
                            button,
                            position: event.position,
                            modifiers: Modifiers::default(),
                            click_count: tap_count,
                        },
                    });
                }
                TouchGestureState::Caught(touch) if touch.id == event.id => {
                    // The release may be the first report of movement.
                    let mut delta = event.position - touch.start_position;
                    let axis = dominant_axis(delta);
                    lock_delta_to_axis(&mut delta, axis);
                    recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                        touch.start_position,
                        delta,
                        TouchPhase::Ended,
                    )));
                }
                TouchGestureState::Panning { touch, axis } if touch.id == event.id => {
                    // The release deliberately contributes no velocity
                    // sample: it usually repeats the last movement's position
                    // with a later timestamp, which would dilute the
                    // estimate. But a release long after the last movement
                    // means the finger had already stopped, so nothing
                    // flings.
                    let finger_stopped =
                        touch
                            .velocity_tracker
                            .latest_sample_time()
                            .is_none_or(|latest| {
                                sampled_at.duration_since(latest) > VELOCITY_ASSUME_STOPPED_GAP
                            });
                    let mut velocity = if finger_stopped {
                        Point::default()
                    } else {
                        touch.velocity_tracker.velocity()
                    };
                    match axis {
                        Axis::Vertical => velocity.x = 0.,
                        Axis::Horizontal => velocity.y = 0.,
                    }
                    let speed = (velocity.x.powi(2) + velocity.y.powi(2)).sqrt();
                    let mut release_delta = event.position - touch.emitted_position;
                    lock_delta_to_axis(&mut release_delta, axis);
                    if speed >= self.tuning.min_fling_velocity {
                        let direction = point(velocity.x / speed, velocity.y / speed);
                        let speed = speed.min(MAX_FLING_VELOCITY);
                        let duration = self.tuning.scroll_physics.fling_duration(speed);
                        if !duration.is_zero() {
                            let total_distance =
                                self.tuning.scroll_physics.fling_distance(speed, duration);
                            // Prediction may have left the content ahead of
                            // the raw release position. Emitting that
                            // correction here would visibly snap the content
                            // backwards just as the fling launches, so fold
                            // it into the fling instead: start the curve
                            // already advanced by the overshoot, keeping the
                            // total travel exact while staying monotonic.
                            let overshoot = -(f32::from(release_delta.x) * direction.x
                                + f32::from(release_delta.y) * direction.y);
                            let overshoot = overshoot.min(total_distance);
                            let emitted_distance = if overshoot > 0. {
                                release_delta +=
                                    point(px(direction.x * overshoot), px(direction.y * overshoot));
                                overshoot
                            } else {
                                0.
                            };
                            self.momentum = Some(Momentum {
                                position: touch.start_position,
                                direction,
                                speed,
                                started_at: now,
                                duration,
                                emitted_distance,
                                moves_content: true,
                                last_step: 0.,
                                idle_steps: 0,
                            });
                        }
                    }
                    // Nothing is left to play when the prediction reached the end.
                    let physics = self.tuning.scroll_physics;
                    let _ = self.momentum.take_if(|momentum| {
                        let end = physics.fling_distance(momentum.speed, momentum.duration);
                        momentum.emitted_distance >= end
                    });
                    recognized.push(RecognizedTouchGesture::Scroll(scroll_event(
                        touch.start_position,
                        release_delta,
                        TouchPhase::Ended,
                    )));
                }
                TouchGestureState::LongPressing(touch) if touch.id == event.id => {
                    recognized.push(RecognizedTouchGesture::LongPress(LongPressEvent {
                        phase: TouchPhase::Ended,
                        start_position: touch.start_position,
                        position: event.position,
                    }));
                }
                TouchGestureState::TouchDragging(touch) if touch.id == event.id => {
                    recognized.push(RecognizedTouchGesture::TouchDrag(TouchDragEvent {
                        phase: TouchPhase::Ended,
                        start_position: touch.start_position,
                        position: event.position,
                    }));
                }
                TouchGestureState::Resting(touch) if touch.id == event.id => {}
                other @ (TouchGestureState::Idle
                | TouchGestureState::Pending { .. }
                | TouchGestureState::Panning { .. }
                | TouchGestureState::Caught(_)
                | TouchGestureState::LongPressing(_)
                | TouchGestureState::TouchDragging(_)
                | TouchGestureState::Pinching(_)
                | TouchGestureState::Resting(_)) => self.state = other,
            },
            TouchPhase::Cancelled => {
                if let Some(touch) = self.single_touch()
                    && touch.id == event.id
                {
                    recognized.extend(self.cancel_touches(Some(event.position)));
                }
            }
        }
        recognized
    }

    pub(crate) fn cancel_touches(
        &mut self,
        position: Option<Point<Pixels>>,
    ) -> Option<RecognizedTouchGesture> {
        match mem::replace(&mut self.state, TouchGestureState::Idle) {
            TouchGestureState::Pending { .. } => {
                self.last_tap = None;
                None
            }
            TouchGestureState::Panning { touch, .. } | TouchGestureState::Caught(touch) => {
                Some(RecognizedTouchGesture::Scroll(scroll_event(
                    touch.start_position,
                    Point::default(),
                    TouchPhase::Cancelled,
                )))
            }
            TouchGestureState::LongPressing(touch) => {
                Some(RecognizedTouchGesture::LongPress(LongPressEvent {
                    phase: TouchPhase::Cancelled,
                    start_position: touch.start_position,
                    position: position.unwrap_or(touch.last_position),
                }))
            }
            TouchGestureState::TouchDragging(touch) => {
                Some(RecognizedTouchGesture::TouchDrag(TouchDragEvent {
                    phase: TouchPhase::Cancelled,
                    start_position: touch.start_position,
                    position: position.unwrap_or(touch.last_position),
                }))
            }
            TouchGestureState::Idle | TouchGestureState::Resting(_) => None,
            TouchGestureState::Pinching(pinch) => {
                Some(pinch.step(0., Radians::default(), TouchPhase::Cancelled))
            }
        }
    }

    /// The touch that is recognized on its own, with its latest raw position.
    fn single_touch(&self) -> Option<PinchTouch> {
        match &self.state {
            TouchGestureState::Idle | TouchGestureState::Pinching(_) => None,
            TouchGestureState::Pending { touch, .. }
            | TouchGestureState::Panning { touch, .. }
            | TouchGestureState::Caught(touch)
            | TouchGestureState::LongPressing(touch)
            | TouchGestureState::TouchDragging(touch) => Some(PinchTouch {
                id: touch.id,
                position: touch.last_position,
            }),
            TouchGestureState::Resting(touch) => Some(*touch),
        }
    }

    pub(crate) fn pending_long_press(&self, now: Instant) -> Option<(TouchId, Duration)> {
        let TouchGestureState::Pending {
            touch,
            deadline,
            long_press_offered: false,
            ..
        } = &self.state
        else {
            return None;
        };
        Some((touch.id, deadline.saturating_duration_since(now)))
    }

    pub(crate) fn offer_long_press(&mut self, id: TouchId) -> Option<RecognizedTouchGesture> {
        let TouchGestureState::Pending {
            touch,
            long_press_offered,
            ..
        } = &mut self.state
        else {
            return None;
        };
        if touch.id != id || *long_press_offered {
            return None;
        }
        *long_press_offered = true;
        Some(RecognizedTouchGesture::LongPress(LongPressEvent {
            phase: TouchPhase::Started,
            start_position: touch.start_position,
            position: touch.last_position,
        }))
    }

    pub(crate) fn resolve_long_press(&mut self, claimed: bool) {
        if !claimed {
            return;
        }
        let state = mem::replace(&mut self.state, TouchGestureState::Idle);
        self.state = match state {
            TouchGestureState::Pending {
                touch,
                long_press_offered: true,
                ..
            } => {
                self.last_tap = None;
                TouchGestureState::LongPressing(touch)
            }
            other @ (TouchGestureState::Idle
            | TouchGestureState::Pending { .. }
            | TouchGestureState::Panning { .. }
            | TouchGestureState::Caught(_)
            | TouchGestureState::LongPressing(_)
            | TouchGestureState::TouchDragging(_)
            | TouchGestureState::Pinching(_)
            | TouchGestureState::Resting(_)) => other,
        };
    }

    pub(crate) fn offer_touch_drag(&mut self, id: TouchId) -> Option<RecognizedTouchGesture> {
        let TouchGestureState::Pending {
            touch,
            touch_drag_offered,
            ..
        } = &mut self.state
        else {
            return None;
        };
        if touch.id != id || *touch_drag_offered {
            return None;
        }
        *touch_drag_offered = true;
        Some(RecognizedTouchGesture::TouchDrag(TouchDragEvent {
            phase: TouchPhase::Started,
            start_position: touch.start_position,
            position: touch.last_position,
        }))
    }

    pub(crate) fn resolve_touch_drag(&mut self, claimed: bool) {
        if !claimed {
            return;
        }
        let state = mem::replace(&mut self.state, TouchGestureState::Idle);
        self.state = match state {
            TouchGestureState::Pending {
                touch,
                touch_drag_offered: true,
                ..
            } => {
                self.last_tap = None;
                TouchGestureState::TouchDragging(touch)
            }
            other @ (TouchGestureState::Idle
            | TouchGestureState::Pending { .. }
            | TouchGestureState::Panning { .. }
            | TouchGestureState::Caught(_)
            | TouchGestureState::LongPressing(_)
            | TouchGestureState::TouchDragging(_)
            | TouchGestureState::Pinching(_)
            | TouchGestureState::Resting(_)) => other,
        };
    }

    pub(crate) fn has_momentum(&self) -> bool {
        self.momentum.is_some()
    }

    /// Stops a fling that other input interrupts, returning the step that closes its scroll
    /// stream.
    pub(crate) fn end_momentum(&mut self) -> Option<RecognizedTouchGesture> {
        let momentum = self.momentum.take()?;
        Some(RecognizedTouchGesture::Scroll(scroll_event(
            momentum.position,
            Point::default(),
            TouchPhase::Ended,
        )))
    }

    /// Advances post-fling momentum to `now`, returning the scroll step to
    /// dispatch, or `None` when no momentum is in progress. The final step
    /// carries [`TouchPhase::Ended`] to close the synthetic scroll stream.
    pub(crate) fn tick_momentum_at(&mut self, now: Instant) -> Option<RecognizedTouchGesture> {
        let momentum = self.momentum.as_mut()?;
        let elapsed = now.duration_since(momentum.started_at);
        let distance = self
            .tuning
            .scroll_physics
            .fling_distance(momentum.speed, elapsed);
        // Prediction overshoot can start momentum ahead of its curve. Hold
        // that position until the curve catches up instead of stepping back.
        let step = (distance - momentum.emitted_distance).max(0.);
        momentum.emitted_distance = momentum.emitted_distance.max(distance);
        momentum.last_step = step;
        let delta = point(
            px(momentum.direction.x * step),
            px(momentum.direction.y * step),
        );
        let position = momentum.position;
        if elapsed >= momentum.duration {
            self.momentum = None;
            Some(RecognizedTouchGesture::Scroll(scroll_event(
                position,
                delta,
                TouchPhase::Ended,
            )))
        } else {
            Some(RecognizedTouchGesture::Scroll(scroll_event(
                position,
                delta,
                TouchPhase::Moved,
            )))
        }
    }

    /// Ends the fling once its steps stop moving content. The window calls it
    /// after it dispatched a step from [`Self::tick_momentum_at`], with whether
    /// that step moved anything.
    ///
    /// A zero step, as when the curve catches up with a prediction, leaves
    /// the catch decision unchanged. Even a fraction of a pixel can tell us
    /// that the content reached its end. Only [`MOMENTUM_IDLE_STEPS`]
    /// steps in a row of at least [`MOMENTUM_REAL_STEP`] pixels that moved
    /// nothing end the fling. The zero-distance [`TouchPhase::Ended`] that closes
    /// its scroll is returned for the window to dispatch, as a catch closes it.
    /// A step that moved starts the count again. A shorter step neither counts
    /// nor starts it again.
    pub(crate) fn end_idle_momentum(&mut self, moved: bool) -> Option<RecognizedTouchGesture> {
        let momentum = self.momentum.as_mut()?;
        if momentum.last_step <= 0. {
            return None;
        }
        momentum.moves_content = moved;
        if momentum.last_step < MOMENTUM_REAL_STEP {
            return None;
        }
        if moved {
            momentum.idle_steps = 0;
            return None;
        }
        momentum.idle_steps += 1;
        if momentum.idle_steps < MOMENTUM_IDLE_STEPS {
            return None;
        }
        let momentum = self.momentum.take()?;
        Some(RecognizedTouchGesture::Scroll(scroll_event(
            momentum.position,
            Point::default(),
            TouchPhase::Ended,
        )))
    }

    /// The momentum's curve, when it runs: when it started and how long it lasts.
    #[cfg(test)]
    pub(crate) fn momentum_curve(&self) -> Option<(Instant, Duration)> {
        self.momentum
            .as_ref()
            .map(|momentum| (momentum.started_at, momentum.duration))
    }
}

fn scroll_event(
    position: Point<Pixels>,
    delta: Point<Pixels>,
    touch_phase: TouchPhase,
) -> ScrollEvent {
    ScrollEvent {
        position,
        delta: ScrollDelta::Pixels(delta),
        modifiers: Modifiers::default(),
        touch_phase,
        source: ScrollSource::Touch,
    }
}

/// Estimates the velocity a touch had at its newest sample.
#[derive(Default)]
struct VelocityTracker {
    samples: VecDeque<(Instant, Point<Pixels>)>,
}

impl VelocityTracker {
    /// Records a sample. A time earlier than the newest sample's is taken as
    /// the newest sample's, so sample times never run backwards.
    fn push(&mut self, time: Instant, position: Point<Pixels>) {
        let time = self
            .latest_sample_time()
            .map_or(time, |latest| time.max(latest));
        self.samples.push_back((time, position));
        while self.samples.len() > VELOCITY_MAX_SAMPLES {
            self.samples.pop_front();
        }
    }

    fn latest_sample_time(&self) -> Option<Instant> {
        self.samples.back().map(|(time, _)| *time)
    }

    /// The velocity at the newest sample, in pixels per second.
    ///
    /// Fits a second-degree polynomial by least squares over the trailing
    /// [`VELOCITY_WINDOW`] and takes its derivative at the newest sample,
    /// like Flutter's `VelocityTracker` and Android's `lsq2` strategy. An
    /// endpoint difference over the same window would report the window's
    /// *average* speed, which for a flick — still accelerating at lift-off —
    /// is roughly half the speed the finger actually had at release.
    fn velocity(&self) -> Point<f32> {
        let Some((newest_time, _)) = self.samples.back() else {
            return Point::default();
        };
        let mut times_seconds: SmallVec<[f64; VELOCITY_MAX_SAMPLES]> = SmallVec::new();
        let mut horizontal: SmallVec<[f64; VELOCITY_MAX_SAMPLES]> = SmallVec::new();
        let mut vertical: SmallVec<[f64; VELOCITY_MAX_SAMPLES]> = SmallVec::new();
        let mut previous_time = *newest_time;
        for (time, position) in self.samples.iter().rev() {
            let age = newest_time.duration_since(*time);
            if age > VELOCITY_WINDOW
                || previous_time.duration_since(*time) > VELOCITY_ASSUME_STOPPED_GAP
            {
                break;
            }
            previous_time = *time;
            times_seconds.push(-age.as_secs_f64());
            horizontal.push(f64::from(f32::from(position.x)));
            vertical.push(f64::from(f32::from(position.y)));
        }

        let elapsed = -times_seconds.last().copied().unwrap_or(0.);
        if elapsed < VELOCITY_MIN_SPAN.as_secs_f64() {
            return Point::default();
        }
        let endpoint_estimate = |values: &[f64]| -> f32 {
            ((values.first().copied().unwrap_or(0.) - values.last().copied().unwrap_or(0.))
                / elapsed) as f32
        };
        if times_seconds.len() < 3 {
            return point(endpoint_estimate(&horizontal), endpoint_estimate(&vertical));
        }
        let fitted_estimate = |values: &[f64]| -> f32 {
            let Some(velocity) = quadratic_velocity_at_newest(&times_seconds, values) else {
                return endpoint_estimate(values);
            };
            // A parabola through a hard brake turns around before the newest
            // sample. A finger that never moved that way has merely stopped.
            let newest = values.first().copied().unwrap_or(0.);
            let last_movement = values
                .iter()
                .find(|value| **value != newest)
                .map_or(0., |value| newest - value);
            let total_movement = newest - values.last().copied().unwrap_or(0.);
            if velocity * last_movement < 0. && velocity * total_movement < 0. {
                0.
            } else {
                velocity as f32
            }
        };
        point(fitted_estimate(&horizontal), fitted_estimate(&vertical))
    }
}

/// Least-squares fit of `value = a0 + a1·t + a2·t²` returning `a1`: the
/// fitted curve's velocity at `t = 0`, which callers place at the newest
/// sample. `None` when the samples are too degenerate to fit (all
/// simultaneous, for example).
fn quadratic_velocity_at_newest(times: &[f64], values: &[f64]) -> Option<f64> {
    // Normalize sample times to [-1, 0] so the 3×3 normal-equation Gram
    // determinant is dimensionless rather than scaling with Δt⁶ (which
    // otherwise rejects 120 Hz and 240 Hz touch input).
    let scale = times.iter().fold(0.0_f64, |acc, &t| acc.max(t.abs()));
    if !scale.is_finite() || scale <= f64::EPSILON {
        return None;
    }
    let count = times.len() as f64;
    let (mut sum_t1, mut sum_t2, mut sum_t3, mut sum_t4) = (0., 0., 0., 0.);
    let (mut sum_v, mut sum_vt, mut sum_vt2) = (0., 0., 0.);
    for (&raw_time, &value) in times.iter().zip(values) {
        let time = raw_time / scale;
        let time_squared = time * time;
        sum_t1 += time;
        sum_t2 += time_squared;
        sum_t3 += time_squared * time;
        sum_t4 += time_squared * time_squared;
        sum_v += value;
        sum_vt += value * time;
        sum_vt2 += value * time_squared;
    }
    // Cramer's rule on the 3×3 normal equations, solved for the linear
    // coefficient only.
    let determinant = count * (sum_t2 * sum_t4 - sum_t3 * sum_t3)
        - sum_t1 * (sum_t1 * sum_t4 - sum_t3 * sum_t2)
        + sum_t2 * (sum_t1 * sum_t3 - sum_t2 * sum_t2);
    // Compare det(VᵀV / n) = det(VᵀV) / n³ against a dimensionless floor so the
    // check stays independent of both refresh rate and sample count. Uniform
    // sampling on [-1, 0] gives 2.3e-3 (n = 3) down to 1/2160 ≈ 4.6e-4 as
    // n -> ∞, while near-simultaneous clusters like [0, -0.1, -16] ms drop to
    // ~1.4e-6 and would amplify 1 px of jitter into ~10,000 px/s.
    if determinant.abs() < 1e-4 * count.powi(3) {
        return None;
    }
    let linear_determinant = count * (sum_vt * sum_t4 - sum_t3 * sum_vt2)
        - sum_v * (sum_t1 * sum_t4 - sum_t3 * sum_t2)
        + sum_t2 * (sum_t1 * sum_vt2 - sum_vt * sum_t2);
    Some((linear_determinant / determinant) / scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{degrees, point, size};

    #[test]
    fn ongoing_scroll_locks_to_dominant_axis() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Started, now);
        assert_eq!(ongoing_scroll.axis, Some(Axis::Horizontal));
        assert_eq!(horizontal_delta, point(px(10.), px(0.)));

        let mut continued_delta = point(px(3.), px(2.));
        ongoing_scroll.filter_at(
            &mut continued_delta,
            TouchPhase::Moved,
            now + Duration::from_millis(1),
        );
        assert_eq!(ongoing_scroll.axis, Some(Axis::Horizontal));
        assert_eq!(continued_delta, point(px(3.), px(0.)));
    }

    #[test]
    fn ongoing_scroll_unlocks_when_direction_changes() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Started, now);

        let mut vertical_delta = point(px(2.), px(10.));
        ongoing_scroll.filter_at(
            &mut vertical_delta,
            TouchPhase::Moved,
            now + Duration::from_millis(1),
        );
        assert_eq!(ongoing_scroll.axis, None);
        assert_eq!(vertical_delta, point(px(2.), px(10.)));
    }

    #[test]
    fn ongoing_scroll_starts_new_gesture_at_timeout_boundary() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Moved, now);

        let mut vertical_delta = point(px(2.), px(10.));
        ongoing_scroll.filter_at(
            &mut vertical_delta,
            TouchPhase::Moved,
            now + SCROLL_EVENT_SEPARATION,
        );
        assert_eq!(ongoing_scroll.axis, Some(Axis::Vertical));
        assert_eq!(vertical_delta, point(px(0.), px(10.)));
    }

    #[test]
    fn ongoing_scroll_ignores_zero_delta_and_resets_when_ended() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Started, now);

        let mut zero_delta = Point::default();
        ongoing_scroll.filter_at(
            &mut zero_delta,
            TouchPhase::Ended,
            now + Duration::from_millis(1),
        );
        assert_eq!(ongoing_scroll.axis, None);

        let mut vertical_delta = point(px(2.), px(3.));
        ongoing_scroll.filter_at(
            &mut vertical_delta,
            TouchPhase::Moved,
            now + Duration::from_millis(2),
        );
        assert_eq!(ongoing_scroll.axis, Some(Axis::Vertical));
        assert_eq!(vertical_delta, point(px(0.), px(3.)));
    }

    #[test]
    fn ongoing_scroll_filters_final_delta_before_resetting() {
        for phase in [TouchPhase::Ended, TouchPhase::Cancelled] {
            let now = Instant::now();
            let mut ongoing_scroll = OngoingScroll::default();
            let mut started = point(px(10.), px(2.));
            ongoing_scroll.filter_at(&mut started, TouchPhase::Started, now);
            assert_eq!(ongoing_scroll.axis, Some(Axis::Horizontal));

            let mut final_delta = point(px(2.), px(4.));
            ongoing_scroll.filter_at(&mut final_delta, phase, now + Duration::from_millis(1));
            assert_eq!(final_delta, point(px(2.), px(0.)), "{phase:?}");
            assert_eq!(ongoing_scroll.axis, None, "{phase:?}");

            let mut next_gesture = point(px(2.), px(4.));
            ongoing_scroll.filter_at(
                &mut next_gesture,
                TouchPhase::Moved,
                now + Duration::from_millis(2),
            );
            assert_eq!(ongoing_scroll.axis, Some(Axis::Vertical), "{phase:?}");
            assert_eq!(next_gesture, point(px(0.), px(4.)), "{phase:?}");
        }
    }

    #[test]
    fn ongoing_scroll_ignores_zero_delta_movement() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Started, now);

        let mut zero_delta = Point::default();
        ongoing_scroll.filter_at(
            &mut zero_delta,
            TouchPhase::Moved,
            now + SCROLL_EVENT_SEPARATION,
        );

        let mut vertical_delta = point(px(2.), px(10.));
        ongoing_scroll.filter_at(
            &mut vertical_delta,
            TouchPhase::Moved,
            now + SCROLL_EVENT_SEPARATION,
        );
        assert_eq!(ongoing_scroll.axis, Some(Axis::Vertical));
        assert_eq!(vertical_delta, point(px(0.), px(10.)));
    }

    #[test]
    fn ongoing_scroll_supports_moved_only_platforms() {
        let now = Instant::now();
        let mut ongoing_scroll = OngoingScroll::default();
        let mut horizontal_delta = point(px(10.), px(2.));
        ongoing_scroll.filter_at(&mut horizontal_delta, TouchPhase::Moved, now);
        assert_eq!(ongoing_scroll.axis, Some(Axis::Horizontal));
        assert_eq!(horizontal_delta, point(px(10.), px(0.)));
    }

    #[test]
    fn touch_within_slop_resolves_to_tap() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        let recognized =
            recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 10., 10.), now);
        assert!(recognized.is_empty());
        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 12., 11.),
            now + Duration::from_millis(20),
        );
        assert!(recognized.is_empty());

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 12., 11.),
            now + Duration::from_millis(60),
        );
        let [RecognizedTouchGesture::Tap { down, up }] = recognized.as_slice() else {
            panic!("expected tap, got {recognized:?}");
        };
        assert_eq!(
            (down.button, up.button),
            (MouseButton::Left, MouseButton::Left)
        );
        assert_eq!(down.click_count, 1);
        assert_eq!(down.position, point(px(12.), px(11.)));
        assert_eq!(up.click_count, 1);
    }

    #[test]
    fn a_pan_moves_as_far_when_the_release_is_its_first_report() {
        let travelled = |phases: &[TouchPhase]| {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let mut now = Instant::now();
            recognizer
                .handle_event_at(&touch_event(TouchId(1), TouchPhase::Started, 20., 80.), now);
            let mut travelled = Point::default();
            for phase in phases {
                now += Duration::from_millis(200);
                for gesture in
                    recognizer.handle_event_at(&touch_event(TouchId(1), *phase, 20., 50.), now)
                {
                    let RecognizedTouchGesture::Scroll(scroll) = gesture else {
                        panic!("expected a scroll, got {gesture:?}");
                    };
                    travelled += scroll.delta.pixel_delta(px(16.), size(px(0.), px(0.)));
                }
            }
            travelled
        };
        let moved = travelled(&[TouchPhase::Moved, TouchPhase::Ended]);
        assert_eq!(moved, point(px(0.), px(-22.)));
        assert_eq!(travelled(&[TouchPhase::Ended]), moved);
    }

    #[test]
    fn touch_release_beyond_slop_starts_and_ends_scroll_without_momentum() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);
        assert!(
            recognizer
                .handle_event_at(&touch_event(touch, TouchPhase::Started, 20., 30.), now)
                .is_empty()
        );
        assert!(
            recognizer
                .handle_event_at(
                    &touch_event(touch, TouchPhase::Moved, 18., 31.),
                    now + Duration::from_millis(8),
                )
                .is_empty()
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 13., 36.),
            now + Duration::from_millis(16),
        );
        let [
            RecognizedTouchGesture::Scroll(started),
            RecognizedTouchGesture::Scroll(ended),
        ] = recognized.as_slice()
        else {
            panic!("Ожидались начало и конец прокрутки, получено {recognized:?}");
        };
        let origin = point(px(20.), px(30.));
        assert_eq!(started.touch_phase, TouchPhase::Started);
        assert_eq!(started.position, origin);
        assert_eq!(
            started.delta.pixel_delta(px(16.), size(px(0.), px(0.))),
            Point::default()
        );
        assert_eq!(ended.touch_phase, TouchPhase::Ended);
        assert_eq!(ended.position, origin);
        assert_eq!(
            ended.delta.pixel_delta(px(16.), size(px(0.), px(0.))),
            Point::default()
        );
        assert!(!recognizer.has_momentum());
    }

    #[test]
    fn touch_release_at_slop_still_resolves_to_tap() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning {
            touch_slop: px(5.),
            ..GestureTuning::default()
        });
        let now = Instant::now();
        let touch = TouchId(1);
        assert!(
            recognizer
                .handle_event_at(&touch_event(touch, TouchPhase::Started, 20., 30.), now)
                .is_empty()
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 23., 34.),
            now + Duration::from_millis(16),
        );
        let [RecognizedTouchGesture::Tap { down, up }] = recognized.as_slice() else {
            panic!("Ожидалось нажатие, получено {recognized:?}");
        };
        let release = point(px(23.), px(34.));
        assert_eq!(down.position, release);
        assert_eq!(up.position, release);
        assert!(!recognizer.has_momentum());
    }

    #[test]
    fn consecutive_taps_accumulate_tap_count() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();

        recognizer.handle_event_at(&touch_event(TouchId(1), TouchPhase::Started, 10., 10.), now);
        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Ended, 10., 10.),
            now + Duration::from_millis(40),
        );

        let second_down = now + Duration::from_millis(200);
        recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Started, 14., 10.),
            second_down,
        );
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Ended, 14., 10.),
            second_down + Duration::from_millis(40),
        );
        let [RecognizedTouchGesture::Tap { down, .. }] = recognized.as_slice() else {
            panic!("expected tap, got {recognized:?}");
        };
        assert_eq!(down.click_count, 2);

        let late_down = second_down + Duration::from_secs(2);
        recognizer.handle_event_at(
            &touch_event(TouchId(3), TouchPhase::Started, 14., 10.),
            late_down,
        );
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(3), TouchPhase::Ended, 14., 10.),
            late_down + Duration::from_millis(40),
        );
        let [RecognizedTouchGesture::Tap { down, .. }] = recognized.as_slice() else {
            panic!("expected tap, got {recognized:?}");
        };
        assert_eq!(down.click_count, 1);
    }

    #[test]
    fn a_pan_between_taps_restarts_the_tap_count() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let mut click_counts = Vec::new();

        for (id, phase, y) in [
            (1, TouchPhase::Started, 100.),
            (1, TouchPhase::Ended, 100.),
            (2, TouchPhase::Started, 100.),
            (2, TouchPhase::Moved, 60.),
            (2, TouchPhase::Ended, 60.),
            (3, TouchPhase::Started, 100.),
            (3, TouchPhase::Ended, 100.),
        ] {
            // The long gap before the release keeps the pan from flinging.
            let time = now + Duration::from_millis(if id == 1 { 0 } else { 100 });
            let time = match (id, phase) {
                (2, TouchPhase::Ended) | (3, _) => time + Duration::from_millis(100),
                _ => time,
            };
            for gesture in
                recognizer.handle_event_at(&touch_event(TouchId(id), phase, 100., y), time)
            {
                if let RecognizedTouchGesture::Tap { down, .. } = gesture {
                    click_counts.push(down.click_count);
                }
            }
        }

        assert_eq!(click_counts, [1, 1]);
    }

    #[test]
    fn cancelling_only_the_active_touch_restarts_the_tap_count() {
        for (cancelled, expected) in [(TouchId(2), 1), (TouchId(3), 2)] {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let now = Instant::now();
            let mut send = |id, phase, millis| {
                recognizer.handle_event_at(
                    &touch_event(id, phase, 10., 10.),
                    now + Duration::from_millis(millis),
                )
            };

            send(TouchId(1), TouchPhase::Started, 0);
            send(TouchId(1), TouchPhase::Ended, 40);
            send(TouchId(2), TouchPhase::Started, 80);
            assert!(send(cancelled, TouchPhase::Cancelled, 100).is_empty());
            let next = if cancelled == TouchId(2) {
                send(TouchId(3), TouchPhase::Started, 120);
                TouchId(3)
            } else {
                TouchId(2)
            };
            let gestures = send(next, TouchPhase::Ended, 160);
            let [RecognizedTouchGesture::Tap { down, up }] = gestures.as_slice() else {
                panic!("expected tap, got {gestures:?}");
            };
            assert_eq!((down.click_count, up.click_count), (expected, expected));
        }
    }

    #[test]
    fn a_swipe_recognized_on_release_restarts_the_tap_count() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let mut click_counts = Vec::new();

        // The swipe is so short that no movement is reported before its release.
        for (id, phase, y, millis) in [
            (1, TouchPhase::Started, 100., 0),
            (1, TouchPhase::Ended, 100., 40),
            (2, TouchPhase::Started, 100., 140),
            (2, TouchPhase::Ended, 60., 160),
            (3, TouchPhase::Started, 100., 260),
            (3, TouchPhase::Ended, 100., 300),
        ] {
            for gesture in recognizer.handle_event_at(
                &touch_event(TouchId(id), phase, 100., y),
                now + Duration::from_millis(millis),
            ) {
                if let RecognizedTouchGesture::Tap { down, .. } = gesture {
                    click_counts.push(down.click_count);
                }
            }
        }

        assert_eq!(click_counts, [1, 1]);
    }

    #[test]
    fn touch_beyond_slop_resolves_to_pan() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 120.),
            now + Duration::from_millis(16),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Started);
        assert_eq!(scroll.position, point(px(100.), px(100.)));
        // The first step carries the 20 px the finger moved, less the 8 px slop.
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(12.))
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 135.),
            now + Duration::from_millis(32),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Moved);
        assert_eq!(scroll.position, point(px(100.), px(100.)));
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(15.))
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 135.),
            now + Duration::from_millis(48),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Ended);
    }

    #[test]
    fn touch_pan_stays_locked_to_its_initial_dominant_axis() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 104., 120.),
            now + Duration::from_millis(16),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        // 20 px moved on the axis, 12 px beyond the 8 px slop.
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(12.))
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 134., 125.),
            now + Duration::from_millis(32),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(5.))
        );
    }

    #[test]
    fn touch_pan_locks_to_horizontal_axis() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 120., 104.),
            now + Duration::from_millis(16),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        // 20 px moved on the axis, 12 px beyond the 8 px slop.
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(12.), px(0.))
        );
    }

    /// Drives one finger down at the first point of `path`, through the rest
    /// of it and up at the last, 16 ms apart, and returns what the recognizer
    /// made of it: each scroll event's phase and delta, in order.
    fn pan_deltas(path: &[(f32, f32)]) -> Vec<(TouchPhase, Point<Pixels>)> {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);
        let mut steps = Vec::new();
        let mut record = |recognized: SmallVec<[RecognizedTouchGesture; 2]>| {
            for gesture in recognized {
                let RecognizedTouchGesture::Scroll(scroll) = gesture else {
                    panic!("expected scroll, got {gesture:?}");
                };
                steps.push((
                    scroll.touch_phase,
                    scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
                ));
            }
        };
        let (x, y) = path[0];
        record(recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, x, y), now));
        for (index, &(x, y)) in path.iter().enumerate().skip(1) {
            record(recognizer.handle_event_at(
                &touch_event(touch, TouchPhase::Moved, x, y),
                now + Duration::from_millis(16 * index as u64),
            ));
        }
        let (x, y) = *path.last().unwrap();
        record(recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, x, y),
            now + Duration::from_millis(16 * path.len() as u64),
        ));
        steps
    }

    /// The sum of a drag's scroll steps: the finger's travel less the slop.
    fn total_delta(steps: &[(TouchPhase, Point<Pixels>)]) -> Point<Pixels> {
        steps
            .iter()
            .fold(Point::default(), |total, (_, delta)| total + *delta)
    }

    // A drag's first step is the movement beyond the slop; the rest of the
    // travel follows, in all four directions.
    #[test]
    fn the_first_pan_step_carries_only_the_movement_beyond_the_slop() {
        assert_eq!(GestureTuning::default().touch_slop, px(8.));

        // Each drag crosses the slop in one `Moved` (20 px), then moves 15 px
        // more. Content starts from rest, so the first step is 12 px (20 - 8)
        // and the finger stays 8 px ahead of the content to the release: the
        // total is the 35 px of travel less the slop (27 px), whichever way
        // the finger goes.
        let drags: [(&str, [(f32, f32); 3], [(f32, f32); 3]); 4] = [
            (
                "down",
                [(100., 100.), (100., 120.), (100., 135.)],
                [(0., 12.), (0., 15.), (0., 27.)],
            ),
            (
                "up",
                [(100., 200.), (100., 180.), (100., 165.)],
                [(0., -12.), (0., -15.), (0., -27.)],
            ),
            (
                "right",
                [(100., 100.), (120., 100.), (135., 100.)],
                [(12., 0.), (15., 0.), (27., 0.)],
            ),
            (
                "left",
                [(200., 100.), (180., 100.), (165., 100.)],
                [(-12., 0.), (-15., 0.), (-27., 0.)],
            ),
        ];
        for (name, path, [first, second, total]) in drags {
            let steps = pan_deltas(&path);
            let [started, moved, ended] = steps.as_slice() else {
                panic!("{name}: expected three scroll events, got {steps:?}");
            };
            let delta = |(x, y): (f32, f32)| point(px(x), px(y));
            assert_eq!(
                *started,
                (TouchPhase::Started, delta(first)),
                "{name}: first step"
            );
            assert_eq!(
                *moved,
                (TouchPhase::Moved, delta(second)),
                "{name}: second step"
            );
            assert_eq!(
                *ended,
                (TouchPhase::Ended, Point::<Pixels>::default()),
                "{name}: the release adds nothing, the finger had stopped"
            );
            assert_eq!(total_delta(&steps), delta(total), "{name}: total");
        }
    }

    // A diagonal first move can be beyond the slop as a distance but under it
    // on its axis. Its first step then carries only what is beyond the slop
    // on that axis.
    #[test]
    fn a_diagonal_first_move_under_the_slop_on_its_axis_starts_with_a_zero_delta() {
        // 6 px right and 6 px down is beyond the 8 px slop as a distance
        // (8.5), so it is a pan, a vertical one (x <= y), but only 6 px of it
        // are on the axis, under the slop: the first step is a `Started` with
        // nothing in it.
        let steps = pan_deltas(&[(100., 100.), (106., 106.), (106., 120.), (106., 135.)]);
        let [started, first, second, ended] = steps.as_slice() else {
            panic!("expected four scroll events, got {steps:?}");
        };
        assert_eq!(*started, (TouchPhase::Started, Point::<Pixels>::default()));
        // Later steps measure from where that first move left the touch, as
        // they always did, so the next two moves (14 and 15 px on the axis)
        // are carried whole, and the 6 px the first move had on its axis are
        // all that stays between the finger and the content.
        assert_eq!(*first, (TouchPhase::Moved, point(px(0.), px(14.))));
        assert_eq!(*second, (TouchPhase::Moved, point(px(0.), px(15.))));
        assert_eq!(*ended, (TouchPhase::Ended, Point::<Pixels>::default()));
        assert_eq!(total_delta(&steps), point(px(0.), px(35. - 6.)));

        // The same, up and to the left.
        let steps = pan_deltas(&[(200., 200.), (194., 194.), (194., 180.), (194., 165.)]);
        assert_eq!(steps[0], (TouchPhase::Started, Point::<Pixels>::default()));
        assert_eq!(steps[1], (TouchPhase::Moved, point(px(0.), px(-14.))));
        assert_eq!(steps[2], (TouchPhase::Moved, point(px(0.), px(-15.))));
        assert_eq!(total_delta(&steps), point(px(0.), px(-(35. - 6.))));

        // A diagonal first move with 10 px on its axis (and 9 off it) is
        // beyond the slop on the axis too: 2 px of content, the rest follows.
        let steps = pan_deltas(&[(100., 100.), (109., 110.), (109., 125.)]);
        assert_eq!(steps[0], (TouchPhase::Started, point(px(0.), px(2.))));
        assert_eq!(steps[1], (TouchPhase::Moved, point(px(0.), px(15.))));
        assert_eq!(total_delta(&steps), point(px(0.), px(25. - 8.)));
    }

    // A catch is not a pending touch, so its first movement is carried whole,
    // with no slop held back.
    #[test]
    fn a_touch_that_catches_a_fling_pans_from_its_first_pixel_with_no_slop_held_back() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let first = TouchId(1);
        let second = TouchId(2);

        recognizer.handle_event_at(&touch_event(first, TouchPhase::Started, 100., 300.), now);
        for step in 1..=3 {
            recognizer.handle_event_at(
                &touch_event(first, TouchPhase::Moved, 100., 300. - step as f32 * 33.),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(
            &touch_event(first, TouchPhase::Ended, 100., 200.),
            now + Duration::from_millis(64),
        );
        assert!(recognizer.has_momentum());

        // The catch ends the fling and opens a zero-delta pan at once.
        let recognized = recognizer.handle_event_at(
            &touch_event(second, TouchPhase::Started, 100., 200.),
            now + Duration::from_millis(200),
        );
        let [_, RecognizedTouchGesture::Scroll(opening)] = recognized.as_slice() else {
            panic!("expected closing and opening scrolls, got {recognized:?}");
        };
        assert_eq!(opening.touch_phase, TouchPhase::Started);

        // The first movement is 20 px, beyond what the slop would allow, and
        // all of it is carried: 20, not 12. The next 15 follow, and the total
        // is the finger's whole travel.
        let mut total = Point::<Pixels>::default();
        for (index, y, expected) in [(1u64, 180., -20.), (2, 165., -15.)] {
            let recognized = recognizer.handle_event_at(
                &touch_event(second, TouchPhase::Moved, 100., y),
                now + Duration::from_millis(200 + 16 * index),
            );
            let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
                panic!("expected scroll, got {recognized:?}");
            };
            assert_eq!(scroll.touch_phase, TouchPhase::Moved);
            let delta = scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.)));
            assert_eq!(delta, point(px(0.), px(expected)));
            total += delta;
        }
        let recognized = recognizer.handle_event_at(
            &touch_event(second, TouchPhase::Ended, 100., 165.),
            now + Duration::from_millis(200 + 16 * 3),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Ended);
        total += scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.)));
        assert_eq!(total, point(px(0.), px(-35.)));
    }

    #[test]
    fn predicted_positions_lead_the_pan_but_totals_converge_on_release() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        // The first pan step scrolls to the predicted position, not the raw one,
        // less the slop: 28 px of predicted travel, 20 px of content.
        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 120.);
        moved.predicted_position = Some(point(px(106.), px(128.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(16));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(20.))
        );

        // The next step is measured from where the previous prediction left
        // the content, so an overshoot is paid back here.
        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 130.);
        moved.predicted_position = Some(point(px(104.), px(134.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(32));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(6.))
        );

        // A release without a fling (the finger stopped long before lifting)
        // targets the raw position: the total scrolled distance equals the
        // finger's actual travel less the first step's slop (30 - 8 px)
        // despite the predictions.
        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 130.),
            now + Duration::from_millis(120),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Ended);
        assert!(!recognizer.has_momentum());
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(-4.))
        );
    }

    #[test]
    fn predicted_positions_do_not_emit_false_reversals() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 120.);
        moved.predicted_position = Some(point(px(100.), px(130.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(16));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        // 30 px of predicted travel, 22 px of content (the 8 px slop held back).
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(22.))
        );

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 125.);
        moved.predicted_position = Some(point(px(100.), px(127.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(32));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            Point::<Pixels>::default()
        );

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 125.);
        moved.predicted_position = Some(point(px(100.), px(126.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(40));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            Point::<Pixels>::default()
        );

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 132.);
        moved.predicted_position = Some(point(px(100.), px(136.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(48));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(6.))
        );

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 124.);
        moved.predicted_position = Some(point(px(100.), px(140.)));
        let recognized = recognizer.handle_event_at(&moved, now + Duration::from_millis(64));
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(-12.))
        );
    }

    #[test]
    fn predicted_overshoot_folds_into_the_fling_without_scrolling_backwards() {
        let now = Instant::now();
        let mut total_with_prediction = 0f32;
        let mut total_without_prediction = 0f32;
        for use_prediction in [true, false] {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let mut total = 0f32;
            let mut drain = |recognized: &[RecognizedTouchGesture], upward_only: bool| {
                for gesture in recognized {
                    let RecognizedTouchGesture::Scroll(scroll) = gesture else {
                        panic!("expected scroll, got {gesture:?}");
                    };
                    let delta = scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))).y;
                    if upward_only {
                        assert!(
                            delta <= px(0.),
                            "content moved backwards by {delta:?} during an upward gesture"
                        );
                    }
                    total += f32::from(delta);
                }
            };

            recognizer.handle_event_at(
                &touch_event(TouchId(1), TouchPhase::Started, 100., 500.),
                now,
            );
            for step in 1..=5u64 {
                let raw_y = 500. - step as f32 * 40.;
                let mut moved = touch_event(TouchId(1), TouchPhase::Moved, 100., raw_y);
                if use_prediction {
                    moved.predicted_position = Some(point(px(100.), px(raw_y - 25.)));
                }
                let recognized =
                    recognizer.handle_event_at(&moved, now + Duration::from_millis(step * 16));
                drain(&recognized, use_prediction);
            }
            // The release leaves the emitted position 25px ahead of the raw
            // one; with prediction the correction must not scroll backwards.
            let recognized = recognizer.handle_event_at(
                &touch_event(TouchId(1), TouchPhase::Ended, 100., 300.),
                now + Duration::from_millis(90),
            );
            drain(&recognized, use_prediction);
            assert!(recognizer.has_momentum());
            let mut tick = now + Duration::from_millis(91);
            while recognizer.has_momentum() {
                if let Some(gesture) = recognizer.tick_momentum_at(tick) {
                    drain(&[gesture], use_prediction);
                }
                tick += Duration::from_millis(16);
            }

            if use_prediction {
                total_with_prediction = total;
            } else {
                total_without_prediction = total;
            }
        }
        // Folding the overshoot into the fling redistributes the travel but
        // must not change where the content comes to rest.
        assert!(
            (total_with_prediction - total_without_prediction).abs() < 0.01,
            "totals diverged: {total_with_prediction} vs {total_without_prediction}"
        );
    }

    #[test]
    fn fast_release_starts_momentum_that_decays_to_a_stop() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 300.), now);
        for step in 1..=5 {
            recognizer.handle_event_at(
                &touch_event(touch, TouchPhase::Moved, 100., 300. - step as f32 * 20.),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 200.),
            now + Duration::from_millis(6 * 16),
        );
        assert!(recognizer.has_momentum());

        let tick = now + Duration::from_millis(6 * 16 + 16);
        let recognized = recognizer.tick_momentum_at(tick);
        let Some(RecognizedTouchGesture::Scroll(scroll)) = recognized else {
            panic!("expected momentum scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Moved);
        assert_eq!(scroll.position, point(px(100.), px(300.)));
        let delta = scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.)));
        assert!(
            delta.y < px(0.),
            "momentum should continue upward, got {delta:?}"
        );
        // The least-squares fit may leave float residue on the motionless axis.
        assert!(
            delta.x.abs() < px(0.001),
            "expected no x motion, got {delta:?}"
        );

        let mut last_phase = TouchPhase::Moved;
        let mut ticks = 0;
        let mut time = tick;
        while recognizer.has_momentum() {
            time += Duration::from_millis(16);
            ticks += 1;
            assert!(ticks < 1000, "momentum never stopped");
            if let Some(RecognizedTouchGesture::Scroll(scroll)) = recognizer.tick_momentum_at(time)
            {
                last_phase = scroll.touch_phase;
            }
        }
        assert_eq!(last_phase, TouchPhase::Ended);
        assert!(recognizer.tick_momentum_at(time).is_none());
    }

    /// A recognizer that a fast flick up released at `released`, its momentum
    /// running from there.
    fn recognizer_flung_up(released: Instant) -> TouchGestureRecognizer {
        let recognizer = flick_up(released, GestureTuning::default());
        assert!(recognizer.has_momentum());
        recognizer
    }

    fn flick_up(released: Instant, tuning: GestureTuning) -> TouchGestureRecognizer {
        let mut recognizer = TouchGestureRecognizer::new(tuning);
        let now = released - Duration::from_millis(6 * 16);
        let touch = TouchId(1);
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 300.), now);
        for step in 1..=5 {
            recognizer.handle_event_at(
                &touch_event(touch, TouchPhase::Moved, 100., 300. - step as f32 * 20.),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Ended, 100., 200.), released);
        recognizer
    }

    #[test]
    fn momentum_ends_after_three_idle_steps_with_the_scroll_end_of_a_catch() {
        let released = Instant::now();
        let mut recognizer = recognizer_flung_up(released);
        let step = |recognizer: &mut TouchGestureRecognizer, n: u64| {
            let at = released + Duration::from_millis(16 * n);
            let Some(RecognizedTouchGesture::Scroll(scroll)) = recognizer.tick_momentum_at(at)
            else {
                panic!("expected a momentum step");
            };
            assert!(
                f32::from(scroll.delta.pixel_delta(px(16.), size(px(0.), px(0.))).y).abs() >= 1.
            );
        };

        for n in 1..=2 {
            step(&mut recognizer, n);
            assert!(recognizer.end_idle_momentum(false).is_none(), "step {n}");
            assert!(recognizer.has_momentum());
        }
        step(&mut recognizer, 3);
        let Some(RecognizedTouchGesture::Scroll(ended)) = recognizer.end_idle_momentum(false)
        else {
            panic!("the third idle step ends the momentum");
        };
        assert_eq!(ended.touch_phase, TouchPhase::Ended);
        assert_eq!(ended.position, point(px(100.), px(300.)));
        assert!(
            ended
                .delta
                .pixel_delta(px(16.), size(px(0.), px(0.)))
                .is_zero()
        );
        assert!(!recognizer.has_momentum());
        assert!(recognizer.end_idle_momentum(false).is_none());
    }

    #[test]
    fn a_step_that_moved_or_moved_under_a_pixel_does_not_end_the_momentum() {
        let released = Instant::now();
        let mut recognizer = recognizer_flung_up(released);

        // Steps that moved something start the count again.
        for (n, moved) in [false, false, true, false, false, true, false, false]
            .into_iter()
            .enumerate()
        {
            let at = released + Duration::from_millis(16 * (n as u64 + 1));
            recognizer.tick_momentum_at(at);
            assert!(recognizer.end_idle_momentum(moved).is_none(), "step {n}");
        }
        assert!(recognizer.has_momentum());

        // A step that is no pixel at all (the same instant again) says nothing,
        // whether or not anything moved.
        let at = released + Duration::from_millis(16 * 8);
        for moved in [false, false, false] {
            recognizer.tick_momentum_at(at);
            assert!(recognizer.end_idle_momentum(moved).is_none());
        }
        assert!(recognizer.has_momentum());
    }

    #[test]
    fn a_zero_step_preserves_the_fling_catch_but_a_blocked_subpixel_step_does_not() {
        let released = Instant::now();
        let at = released + Duration::from_micros(400);
        for overshoot in [0., 25.] {
            let mut recognizer = recognizer_flung_up(released);
            recognizer.momentum.as_mut().unwrap().emitted_distance = overshoot;
            recognizer.tick_momentum_at(at);
            assert!(recognizer.end_idle_momentum(false).is_none());
            let momentum = recognizer.momentum.as_ref().unwrap();
            assert_eq!(momentum.idle_steps, 0);
            if overshoot > 0. {
                assert_eq!(momentum.last_step, 0.);
            } else {
                assert!(momentum.last_step > 0. && momentum.last_step < MOMENTUM_REAL_STEP);
            }

            let touch = |phase| touch_event(TouchId(2), phase, 100., 200.);
            recognizer.handle_event_at(&touch(TouchPhase::Started), at);
            let gestures = recognizer.handle_event_at(&touch(TouchPhase::Ended), at);
            if overshoot > 0. {
                let [RecognizedTouchGesture::Scroll(scroll)] = gestures.as_slice() else {
                    panic!("expected a catch, got {gestures:?}");
                };
                assert_eq!(scroll.touch_phase, TouchPhase::Ended);
            } else {
                assert!(matches!(
                    gestures.as_slice(),
                    [RecognizedTouchGesture::Tap { .. }]
                ));
            }
        }
    }

    #[test]
    fn diagonal_release_flings_only_on_locked_axis() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 300.), now);
        for step in 1..=5 {
            let recognized = recognizer.handle_event_at(
                &touch_event(
                    touch,
                    TouchPhase::Moved,
                    100. + step as f32 * 3.,
                    300. - step as f32 * 20.,
                ),
                now + Duration::from_millis(step * 16),
            );
            let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
                panic!("expected scroll, got {recognized:?}");
            };
            assert_eq!(
                scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))).x,
                px(0.)
            );
        }
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 115., 200.),
            now + Duration::from_millis(6 * 16),
        );
        assert!(recognizer.has_momentum());

        let mut time = now + Duration::from_millis(6 * 16);
        while recognizer.has_momentum() {
            time += Duration::from_millis(16);
            if let Some(RecognizedTouchGesture::Scroll(scroll)) = recognizer.tick_momentum_at(time)
            {
                let delta = scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.)));
                assert_eq!(delta.x, px(0.));
                assert!(delta.y <= px(0.));
            }
        }
    }

    #[test]
    fn slow_release_does_not_start_momentum() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 300.), now);
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 280.),
            now + Duration::from_millis(16),
        );
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 279.),
            now + Duration::from_millis(500),
        );
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 279.),
            now + Duration::from_millis(600),
        );
        assert!(!recognizer.has_momentum());
    }

    #[test]
    fn new_touch_interrupts_momentum() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();

        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Started, 100., 300.),
            now,
        );
        for step in 1..=3 {
            recognizer.handle_event_at(
                &touch_event(
                    TouchId(1),
                    TouchPhase::Moved,
                    100.,
                    300. - step as f32 * 33.,
                ),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Ended, 100., 200.),
            now + Duration::from_millis(64),
        );
        assert!(recognizer.has_momentum());

        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Started, 100., 200.),
            now + Duration::from_millis(200),
        );
        assert!(!recognizer.has_momentum());
        let [
            RecognizedTouchGesture::Scroll(closing),
            RecognizedTouchGesture::Scroll(opening),
        ] = recognized.as_slice()
        else {
            panic!("expected closing and opening scrolls, got {recognized:?}");
        };
        assert_eq!(closing.touch_phase, TouchPhase::Ended);
        assert!(
            closing
                .delta
                .pixel_delta(px(16.), size(px(16.), px(16.)))
                .is_zero()
        );
        assert_eq!(opening.touch_phase, TouchPhase::Started);
        assert!(
            opening
                .delta
                .pixel_delta(px(16.), size(px(16.), px(16.)))
                .is_zero()
        );
    }

    fn recognizer_in_a_fling(released: Instant) -> TouchGestureRecognizer {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        for (phase, y, before) in [
            (TouchPhase::Started, 300., 48),
            (TouchPhase::Moved, 250., 32),
            (TouchPhase::Moved, 200., 16),
            (TouchPhase::Ended, 200., 8),
        ] {
            let time = released - Duration::from_millis(before);
            recognizer.handle_event_at(&touch_event(touch, phase, 100., y), time);
        }
        assert!(recognizer.has_momentum());
        recognizer
    }

    #[test]
    fn a_stationary_sample_after_a_catch_preserves_the_next_flick() {
        let now = Instant::now();
        let mut recognizer = recognizer_in_a_fling(now);
        let touch = TouchId(2);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 200.), now);
        let stationary = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 200.),
            now + Duration::from_millis(48),
        );
        assert!(stationary.is_empty());

        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 184.),
            now + Duration::from_millis(64),
        );
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 184.),
            now + Duration::from_millis(72),
        );

        let momentum = recognizer
            .momentum
            .as_ref()
            .expect("the second flick flings");
        assert!((momentum.speed - 1000.).abs() < 1.);
        assert_eq!(momentum.direction, point(0., -1.));
    }

    #[test]
    fn catching_a_fling_pans_immediately_and_never_taps() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();

        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Started, 100., 300.),
            now,
        );
        for step in 1..=3 {
            recognizer.handle_event_at(
                &touch_event(
                    TouchId(1),
                    TouchPhase::Moved,
                    100.,
                    300. - step as f32 * 33.,
                ),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Ended, 100., 200.),
            now + Duration::from_millis(64),
        );
        assert!(recognizer.has_momentum());

        recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Started, 100., 200.),
            now + Duration::from_millis(200),
        );

        // A movement well within the slop scrolls immediately.
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Moved, 100., 197.),
            now + Duration::from_millis(216),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Moved);
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(-3.))
        );

        // Releasing the catch is not a tap.
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Ended, 100., 197.),
            now + Duration::from_millis(232),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Ended);
    }

    #[test]
    fn catching_a_fling_scrolls_movement_first_reported_on_release() {
        let now = Instant::now();
        for (x, y, expected) in [
            (112., 203., point(px(12.), px(0.))),
            (101., 197., point(px(0.), px(-3.))),
            (100., 200., Point::default()),
        ] {
            let mut recognizer = recognizer_in_a_fling(now);
            let touch = TouchId(2);
            recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 200.), now);
            let recognized = recognizer.handle_event_at(
                &touch_event(touch, TouchPhase::Ended, x, y),
                now + Duration::from_millis(16),
            );
            let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
                panic!("expected closing scroll, got {recognized:?}");
            };
            assert_eq!(scroll.touch_phase, TouchPhase::Ended);
            assert_eq!(scroll.position, point(px(100.), px(200.)));
            assert!(matches!(scroll.delta, ScrollDelta::Pixels(delta) if delta == expected));
            assert!(!recognizer.has_momentum());
        }
    }

    #[test]
    fn catching_a_fling_takes_the_axis_from_the_new_touch() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();

        // A fast horizontal pan flings sideways.
        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Started, 300., 300.),
            now,
        );
        for step in 1..=3 {
            recognizer.handle_event_at(
                &touch_event(
                    TouchId(1),
                    TouchPhase::Moved,
                    300. - step as f32 * 33.,
                    300.,
                ),
                now + Duration::from_millis(step * 16),
            );
        }
        recognizer.handle_event_at(
            &touch_event(TouchId(1), TouchPhase::Ended, 200., 300.),
            now + Duration::from_millis(64),
        );
        assert!(recognizer.has_momentum());

        // A finger that catches it and moves up scrolls up: the fling's axis
        // is not this touch's axis.
        recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Started, 200., 300.),
            now + Duration::from_millis(200),
        );
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Moved, 201., 280.),
            now + Duration::from_millis(216),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Moved);
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(-20.))
        );

        // And stays on that axis for the rest of the pan.
        let recognized = recognizer.handle_event_at(
            &touch_event(TouchId(2), TouchPhase::Moved, 205., 260.),
            now + Duration::from_millis(232),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected scroll, got {recognized:?}");
        };
        assert_eq!(
            scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))),
            point(px(0.), px(-20.))
        );
    }

    #[test]
    fn cancelled_pan_emits_cancelled_scroll_and_no_tap() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 150.),
            now + Duration::from_millis(16),
        );
        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Cancelled, 100., 150.),
            now + Duration::from_millis(32),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected cancelled scroll, got {recognized:?}");
        };
        assert_eq!(scroll.touch_phase, TouchPhase::Cancelled);
        assert!(!recognizer.has_momentum());

        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);
        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Cancelled, 100., 102.),
            now + Duration::from_millis(16),
        );
        assert!(recognized.is_empty(), "cancelled tap must not click");
    }

    #[test]
    fn two_touches_pinch_around_their_middle_point() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        recognizer.handle_event(&touch_event(TouchId(1), TouchPhase::Started, 100., 100.));

        for (id, phase, x, y, expected) in [
            (
                2,
                TouchPhase::Started,
                300.,
                100.,
                &[(TouchPhase::Started, 200., 100., 0.)][..],
            ),
            (2, TouchPhase::Moved, 300., 100., &[]),
            (
                2,
                TouchPhase::Moved,
                500.,
                100.,
                &[(TouchPhase::Moved, 300., 100., 1.)],
            ),
            (
                1,
                TouchPhase::Moved,
                200.,
                500.,
                &[(TouchPhase::Moved, 350., 300., 0.25)],
            ),
            (
                1,
                TouchPhase::Moved,
                200.,
                100.,
                &[(TouchPhase::Moved, 350., 100., -0.4)],
            ),
            (
                2,
                TouchPhase::Ended,
                350.,
                100.,
                &[
                    (TouchPhase::Moved, 275., 100., -0.5),
                    (TouchPhase::Ended, 275., 100., 0.),
                ],
            ),
        ] {
            let recognized = recognizer.handle_event(&touch_event(TouchId(id), phase, x, y));
            assert_pinch_steps(&recognized, point(px(200.), px(100.)), expected);
        }
    }

    #[test]
    fn a_second_touch_cancels_what_the_first_one_has_begun() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Begun {
            Nothing,
            Pan,
            Catch,
            LongPress,
            TouchDrag,
        }

        for begun in [
            Begun::Nothing,
            Begun::Pan,
            Begun::Catch,
            Begun::LongPress,
            Begun::TouchDrag,
        ] {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let now = Instant::now();
            let at = |millis| now + Duration::from_millis(millis);
            let first = TouchId(8);
            let send = |recognizer: &mut TouchGestureRecognizer, id, phase, y, millis| {
                recognizer.handle_event_at(&touch_event(id, phase, 100., y), at(millis))
            };
            if begun == Begun::Catch {
                for (phase, y, millis) in [
                    (TouchPhase::Started, 300., 0),
                    (TouchPhase::Moved, 260., 10),
                    (TouchPhase::Moved, 220., 20),
                    (TouchPhase::Ended, 220., 20),
                ] {
                    send(&mut recognizer, TouchId(7), phase, y, millis);
                }
                assert!(recognizer.has_momentum());
            }
            send(&mut recognizer, first, TouchPhase::Started, 100., 30);
            let mut last_y = 100.;
            match begun {
                Begun::Nothing | Begun::Catch => {}
                Begun::Pan => {
                    for (y, millis) in [(140., 40), (180., 50)] {
                        send(&mut recognizer, first, TouchPhase::Moved, y, millis);
                    }
                    last_y = 180.;
                }
                Begun::LongPress => {
                    assert!(recognizer.offer_long_press(first).is_some());
                    recognizer.resolve_long_press(true);
                    send(&mut recognizer, first, TouchPhase::Moved, 120., 40);
                    last_y = 120.;
                }
                Begun::TouchDrag => {
                    assert!(recognizer.offer_touch_drag(first).is_some());
                    recognizer.resolve_touch_drag(true);
                    send(&mut recognizer, first, TouchPhase::Moved, 120., 40);
                    last_y = 120.;
                }
            }

            let mut recognized =
                send(&mut recognizer, TouchId(9), TouchPhase::Started, 300., 60).into_vec();
            let start = point(px(100.), px((last_y + 300.) / 2.));
            assert_pinch_steps(
                &recognized.split_off(recognized.len() - 1),
                start,
                &[(TouchPhase::Started, 100., start.y.into(), 0.)],
            );
            match (begun, recognized.as_slice()) {
                (Begun::Nothing, []) => {}
                (Begun::Pan | Begun::Catch, [RecognizedTouchGesture::Scroll(scroll)]) => {
                    assert_eq!(scroll.touch_phase, TouchPhase::Cancelled);
                    assert_eq!(scroll.position, point(px(100.), px(100.)));
                    let ScrollDelta::Pixels(delta) = scroll.delta else {
                        panic!("touches scroll by pixels");
                    };
                    assert_eq!(delta, Point::default());
                }
                (Begun::LongPress, [RecognizedTouchGesture::LongPress(long_press)]) => {
                    assert_eq!(long_press.phase, TouchPhase::Cancelled);
                    assert_eq!(long_press.position, point(px(100.), px(last_y)));
                }
                (Begun::TouchDrag, [RecognizedTouchGesture::TouchDrag(touch_drag)]) => {
                    assert_eq!(touch_drag.phase, TouchPhase::Cancelled);
                    assert_eq!(touch_drag.position, point(px(100.), px(last_y)));
                }
                (begun, recognized) => panic!("{begun:?}: unexpected {recognized:?}"),
            }

            for id in [first, TouchId(9)] {
                assert!(recognizer.pending_long_press(at(70)).is_none());
                assert!(recognizer.offer_long_press(id).is_none());
                assert!(recognizer.offer_touch_drag(id).is_none());
            }
            send(&mut recognizer, first, TouchPhase::Ended, last_y, 70);
            send(&mut recognizer, TouchId(9), TouchPhase::Ended, 300., 80);
            assert!(!recognizer.has_momentum(), "{begun:?} flings");
        }
    }

    #[test]
    fn a_touch_left_over_from_a_pinch_does_nothing_until_another_one_lands() {
        for (lifted, left) in [(TouchId(2), TouchId(3)), (TouchId(3), TouchId(2))] {
            for phase in [TouchPhase::Ended, TouchPhase::Cancelled] {
                let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
                let now = Instant::now();
                let mut send = |id, phase, x| {
                    recognizer.handle_event_at(&touch_event(id, phase, x, 100.), now)
                };
                send(TouchId(1), TouchPhase::Started, 100.);
                send(TouchId(1), TouchPhase::Ended, 100.);
                send(TouchId(2), TouchPhase::Started, 100.);
                send(TouchId(3), TouchPhase::Started, 100.);
                assert_eq!(send(lifted, TouchPhase::Ended, 100.).len(), 1);
                for (id, phase, x) in [
                    (left, TouchPhase::Started, 500.),
                    (left, TouchPhase::Moved, 200.),
                    (lifted, TouchPhase::Moved, 0.),
                    (lifted, TouchPhase::Ended, 0.),
                    (lifted, TouchPhase::Cancelled, 0.),
                ] {
                    assert!(send(id, phase, x).is_empty());
                }

                assert_pinch_steps(
                    &send(TouchId(4), TouchPhase::Started, 400.),
                    point(px(300.), px(100.)),
                    &[(TouchPhase::Started, 300., 100., 0.)],
                );
                assert_eq!(send(TouchId(4), TouchPhase::Ended, 400.).len(), 1);
                assert!(send(left, phase, 200.).is_empty());

                send(TouchId(5), TouchPhase::Started, 100.);
                let recognized = send(TouchId(5), TouchPhase::Ended, 100.);
                let [RecognizedTouchGesture::Tap { down, .. }] = recognized.as_slice() else {
                    panic!("expected tap, got {recognized:?}");
                };
                assert_eq!(down.click_count, 1);
            }
        }
    }

    #[test]
    fn a_third_touch_changes_nothing_during_a_pinch() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        for (id, x) in [(1, 100.), (2, 200.)] {
            recognizer.handle_event(&touch_event(TouchId(id), TouchPhase::Started, x, 100.));
        }
        for phase in [
            TouchPhase::Started,
            TouchPhase::Moved,
            TouchPhase::Cancelled,
            TouchPhase::Ended,
        ] {
            let recognized = recognizer.handle_event(&touch_event(TouchId(3), phase, 900., 900.));
            assert!(recognized.is_empty(), "{phase:?}: {recognized:?}");
        }
        assert_pinch_steps(
            &recognizer.handle_event(&touch_event(TouchId(2), TouchPhase::Moved, 300., 100.)),
            point(px(150.), px(100.)),
            &[(TouchPhase::Moved, 200., 100., 1.)],
        );
    }

    #[test]
    fn a_cancelled_touch_cancels_the_pinch_where_it_was() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        for (id, x) in [(1, 100.), (2, 200.)] {
            recognizer.handle_event(&touch_event(TouchId(id), TouchPhase::Started, x, 100.));
        }
        // Browsers send no position with a cancelled pointer.
        assert_pinch_steps(
            &recognizer.handle_event(&touch_event(TouchId(1), TouchPhase::Cancelled, 0., 0.)),
            point(px(150.), px(100.)),
            &[(TouchPhase::Cancelled, 150., 100., 0.)],
        );
        assert!(
            recognizer
                .handle_event(&touch_event(TouchId(2), TouchPhase::Cancelled, 0., 0.))
                .is_empty()
        );
    }

    #[test]
    fn touches_that_meet_zoom_by_a_finite_amount() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        for (id, x) in [(1, 100.), (2, 200.)] {
            recognizer.handle_event(&touch_event(TouchId(id), TouchPhase::Started, x, 100.));
        }
        let start = point(px(150.), px(100.));
        for (x, delta) in [(100., -0.92), (104., 0.), (200., 11.5)] {
            assert_pinch_steps(
                &recognizer.handle_event(&touch_event(TouchId(2), TouchPhase::Moved, x, 100.)),
                start,
                &[(TouchPhase::Moved, (100. + x) / 2., 100., delta)],
            );
        }
    }

    #[test]
    fn two_touches_turn_clockwise_around_each_other() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        for (id, x) in [(1, 100.), (2, 200.)] {
            recognizer.handle_event(&touch_event(TouchId(id), TouchPhase::Started, x, 100.));
        }
        for (id, phase, x, y, expected) in [
            // From the right of the other touch to below it, at the same distance.
            (2, TouchPhase::Moved, 100., 200., &[(0., 90.)][..]),
            // On past the direction where the angle of the pair changes its sign.
            (2, TouchPhase::Moved, 0., 100., &[(0., 90.)]),
            (2, TouchPhase::Moved, 100., 0., &[(0., 90.)]),
            // The other touch turns the pair as well, here back.
            (1, TouchPhase::Moved, 200., 0., &[(0., -90.)]),
            // Farther apart in the same direction is no turn.
            (1, TouchPhase::Moved, 300., 0., &[(1., 0.)]),
            // Touches that meet and pass each other don't turn.
            (1, TouchPhase::Moved, 103., 3., &[(-0.96, 0.)]),
            (1, TouchPhase::Moved, 0., 0., &[(11.5, 0.)]),
            (1, TouchPhase::Ended, 100., 100., &[(0., -90.), (0., 0.)]),
        ] {
            let recognized = recognizer.handle_event(&touch_event(TouchId(id), phase, x, y));
            assert_eq!(recognized.len(), expected.len(), "{recognized:?}");
            for (recognized, (delta, turn)) in recognized.iter().zip(expected) {
                let RecognizedTouchGesture::Pinch { event, .. } = recognized else {
                    panic!("expected a pinch, got {recognized:?}");
                };
                assert!((event.delta - delta).abs() < 1e-5, "{event:?}");
                assert!(
                    (event.rotation - degrees(*turn)).0.abs() < 1e-5,
                    "{event:?}"
                );
            }
        }
    }

    #[track_caller]
    fn assert_pinch_steps(
        recognized: &[RecognizedTouchGesture],
        start: Point<Pixels>,
        expected: &[(TouchPhase, f32, f32, f32)],
    ) {
        assert_eq!(recognized.len(), expected.len(), "{recognized:?}");
        for (recognized, (phase, x, y, delta)) in recognized.iter().zip(expected) {
            let RecognizedTouchGesture::Pinch {
                start_position,
                event,
            } = recognized
            else {
                panic!("expected a pinch, got {recognized:?}");
            };
            assert_eq!(*start_position, start);
            assert_eq!(event.phase, *phase);
            assert_eq!(event.position, point(px(*x), px(*y)));
            assert!((event.delta - delta).abs() < 1e-5, "{event:?}");
        }
    }

    #[test]
    fn spline_position_table_matches_the_bezier_curve() {
        let samples = friction_spline::spline_position_samples();
        // AOSP's initializer solves sample 0 numerically like every other
        // sample, so it lands within solver tolerance of zero, not at zero.
        assert!(samples[0].abs() < 1e-4);
        assert_eq!(samples[100], 1.);
        for window in samples.windows(2) {
            assert!(window[0] < window[1], "table must be strictly increasing");
        }
        // Each table entry must lie on the defining parametric Bezier: for
        // sample i there must be a curve parameter whose time component is
        // i/100 and whose position component is the stored value.
        for (i, &stored_position) in samples.iter().enumerate().take(100) {
            let alpha = i as f32 / 100.;
            let (mut lower, mut upper) = (0f32, 1f32);
            for _ in 0..50 {
                let middle = (lower + upper) / 2.;
                let (time, _) = friction_spline::bezier_time_and_position(middle);
                if time > alpha {
                    upper = middle;
                } else {
                    lower = middle;
                }
            }
            let (time, position) = friction_spline::bezier_time_and_position((lower + upper) / 2.);
            assert!(
                (time - alpha).abs() < 1e-4,
                "sample {i}: time {time} != {alpha}"
            );
            assert!(
                (position - stored_position).abs() < 1e-3,
                "sample {i}: position {position} != stored {stored_position}"
            );
        }
    }

    #[test]
    fn fling_curves_are_sane_for_both_physics() {
        for physics in [ScrollPhysics::ios(), ScrollPhysics::android()] {
            let slow = physics.fling_duration(500.);
            let fast = physics.fling_duration(4000.);
            assert!(slow > Duration::ZERO, "{physics:?}");
            assert!(fast > slow, "faster flings must coast longer: {physics:?}");

            let halfway = physics.fling_distance(4000., fast / 2);
            let total = physics.fling_distance(4000., fast);
            assert!(halfway > 0. && halfway < total, "{physics:?}");
            assert!(
                physics.fling_distance(4000., fast * 2) == total,
                "distance must not grow past the fling duration: {physics:?}"
            );
            assert!(
                physics.fling_distance(4000., fast) > physics.fling_distance(500., slow),
                "faster flings must travel further: {physics:?}"
            );
        }
    }

    #[test]
    fn unrepresentable_fling_durations_skip_momentum() {
        let check = |scroll_physics: ScrollPhysics| {
            assert_eq!(scroll_physics.fling_duration(1000.), Duration::ZERO);
            let tuning = GestureTuning {
                scroll_physics,
                ..GestureTuning::default()
            };
            assert!(!flick_up(Instant::now(), tuning).has_momentum());
        };

        for decay_per_ms in [1., 1.5, -0.5, f32::NAN, f32::NEG_INFINITY] {
            check(ScrollPhysics::Exponential { decay_per_ms });
        }
        for friction in [0., -0.015, f32::NAN, f32::MIN_POSITIVE] {
            check(ScrollPhysics::FrictionSpline {
                friction,
                pixels_per_inch: 160.,
            });
        }
        for pixels_per_inch in [0., -160., f32::NAN] {
            check(ScrollPhysics::FrictionSpline {
                friction: 0.015,
                pixels_per_inch,
            });
        }
        for physics in [ScrollPhysics::ios(), ScrollPhysics::android()] {
            for speed in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
                assert_eq!(physics.fling_duration(speed), Duration::ZERO);
            }
        }
    }

    #[test]
    fn momentum_is_frame_rate_independent() {
        // The same fling ticked at 60Hz and as one huge stalled frame must
        // cover identical ground.
        let total_distance_with_tick_length = |tick: Duration| -> f32 {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning {
                scroll_physics: ScrollPhysics::android(),
                ..GestureTuning::default()
            });
            let now = Instant::now();
            recognizer.handle_event_at(
                &touch_event(TouchId(1), TouchPhase::Started, 100., 500.),
                now,
            );
            for step in 1..=3 {
                recognizer.handle_event_at(
                    &touch_event(
                        TouchId(1),
                        TouchPhase::Moved,
                        100.,
                        500. - step as f32 * 40.,
                    ),
                    now + Duration::from_millis(step * 16),
                );
            }
            recognizer.handle_event_at(
                &touch_event(TouchId(1), TouchPhase::Ended, 100., 380.),
                now + Duration::from_millis(64),
            );
            assert!(recognizer.has_momentum());

            let mut total = 0f32;
            let mut time = now + Duration::from_millis(64);
            let mut guard = 0;
            while recognizer.has_momentum() {
                time += tick;
                guard += 1;
                assert!(guard < 10_000, "momentum never stopped");
                if let Some(RecognizedTouchGesture::Scroll(scroll)) =
                    recognizer.tick_momentum_at(time)
                {
                    total += f32::from(scroll.delta.pixel_delta(px(16.), size(px(16.), px(16.))).y);
                }
            }
            total
        };

        let smooth = total_distance_with_tick_length(Duration::from_millis(16));
        let stalled = total_distance_with_tick_length(Duration::from_secs(10));
        assert!(
            (smooth - stalled).abs() < 0.01,
            "expected identical fling distance, got {smooth} vs {stalled}"
        );
    }

    #[test]
    fn flick_velocity_reflects_release_speed_not_window_average() {
        // A uniformly accelerating flick: position grows quadratically, so
        // the speed at the newest sample (2·k·t) is twice the window
        // average (k·t). The estimator must report the former.
        let mut velocity_tracker = VelocityTracker::default();
        let start = Instant::now();
        for step in 0..=6 {
            let t = step as f32 * 0.016;
            velocity_tracker.push(
                start + Duration::from_millis(step * 16),
                point(px(0.), px(1000. * t * t)),
            );
        }
        let velocity = velocity_tracker.velocity();
        let release_speed = 2. * 1000. * 0.096;
        assert!(
            (velocity.y - release_speed).abs() < 1.,
            "expected ≈{release_speed} px/s at release, got {} px/s",
            velocity.y
        );
        assert_eq!(velocity.x, 0.);
    }

    #[test]
    fn flick_velocity_stays_accurate_on_high_refresh_touch_input() {
        // Uniformly accelerating flick sampled at 240 Hz (3 and 4 samples) and
        // jittered 120 Hz: the unnormalized 3x3 Gram determinant scales with
        // Δt⁶ and drops below 1e-12, falling back to the half-speed average.
        let start = Instant::now();
        for schedule in [&[0u64, 4, 8][..], &[0u64, 4, 8, 12][..], &[0u64, 7, 15][..]] {
            let mut velocity_tracker = VelocityTracker::default();
            for &ms in schedule {
                let t = ms as f32 / 1000.;
                velocity_tracker.push(
                    start + Duration::from_millis(ms),
                    point(px(0.), px(1000. * t * t)),
                );
            }
            let velocity = velocity_tracker.velocity();
            let t_last = schedule[schedule.len() - 1] as f32 / 1000.;
            let release_speed = 2. * 1000. * t_last;
            assert!(
                (velocity.y - release_speed).abs() < 1.,
                "schedule={schedule:?}: expected ≈{release_speed} px/s at release, got {} px/s",
                velocity.y
            );
            assert_eq!(velocity.x, 0.);
        }

        // Degenerate timestamp inputs must still return None.
        assert_eq!(
            quadratic_velocity_at_newest(&[0.0, 0.0, -0.008], &[10.0, 10.0, 0.0]),
            None
        );
        assert_eq!(
            quadratic_velocity_at_newest(&[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0]),
            None
        );
    }

    #[test]
    fn flick_velocity_rejects_near_simultaneous_samples_on_normalized_times() {
        // Samples at 0, -0.1, and -16 ms relative to the newest sample with 1 px
        // of noise across the 0.1 ms pair must fall back to the endpoint
        // average (~1062.5 px/s) instead of amplifying noise to ~10,000 px/s.
        let start = Instant::now();
        let mut tracker = VelocityTracker::default();
        tracker.push(start, point(px(0.), px(0.)));
        tracker.push(
            start + Duration::from_micros(15_900),
            point(px(0.), px(16.)),
        );
        tracker.push(
            start + Duration::from_micros(16_000),
            point(px(0.), px(17.)),
        );
        let velocity = tracker.velocity();
        let expected_average = 17.0_f32 / 0.016_f32;
        assert!(
            (velocity.y - expected_average).abs() < 1.,
            "expected endpoint average ≈{expected_average} px/s, got {} px/s",
            velocity.y
        );
        assert_eq!(velocity.x, 0.);

        assert_eq!(
            quadratic_velocity_at_newest(&[0.0, -0.0001, -0.016], &[17.0, 16.0, 0.0]),
            None
        );
        assert_eq!(
            quadratic_velocity_at_newest(&[0.0, -0.0159, -0.016], &[17.0, 1.0, 0.0]),
            None
        );
        assert_eq!(
            quadratic_velocity_at_newest(
                &[0.0, -0.0001, -0.0002, -0.016],
                &[17.0, 16.0, 16.0, 0.0],
            ),
            None
        );

        // Realistic uneven high-refresh input (240 Hz after a 35 ms stall)
        // must still use the quadratic fit.
        let mut uneven = VelocityTracker::default();
        let schedule = [0u64, 35, 39, 43];
        for ms in schedule {
            let t = ms as f32 / 1000.;
            uneven.push(
                start + Duration::from_millis(ms),
                point(px(0.), px(1000. * t * t)),
            );
        }
        let uneven_velocity = uneven.velocity();
        let release_speed = 2. * 1000. * 0.043;
        assert!(
            (uneven_velocity.y - release_speed).abs() < 1.,
            "expected ≈{release_speed} px/s at release, got {} px/s",
            uneven_velocity.y
        );
    }

    #[test]
    fn release_velocity_follows_sample_times_not_arrival() {
        // A finger moving steadily up at 1000 px/s, sampled every 16 ms. A
        // slow frame held samples 2–5 back, and they arrived together once
        // it ended: by arrival time the finger jumped 64 px in no time at all.
        let start = Instant::now();
        let sampled = |step: u64| start + Duration::from_millis(16 * step);
        let event = |phase, step: u64| TouchEvent {
            timestamp: Some(sampled(step)),
            ..touch_event(TouchId(1), phase, 50., 400. - 16. * step as f32)
        };
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        recognizer.handle_event_at(&event(TouchPhase::Started, 0), sampled(0));
        for step in 1..=6 {
            let arrival = match step {
                2..=5 => sampled(5) + Duration::from_millis(2),
                _ => sampled(step) + Duration::from_millis(1),
            };
            recognizer.handle_event_at(&event(TouchPhase::Moved, step), arrival);
        }
        recognizer.handle_event_at(
            &event(TouchPhase::Ended, 6),
            sampled(6) + Duration::from_millis(2),
        );

        let momentum = recognizer.momentum.as_ref().expect("the release flings");
        assert!(
            (momentum.speed - 1000.).abs() < 10.,
            "expected ≈1000 px/s, got {} px/s",
            momentum.speed
        );
    }

    #[test]
    fn a_sample_stamped_before_the_newest_does_not_stop_a_fling() {
        // A steady 1000 px/s pan whose last report repeats the newest
        // position under an older timestamp. Taken at face value it would
        // be the newest sample, and the release would look like it followed
        // a pause.
        let start = Instant::now();
        let sampled = |step: u64| start + Duration::from_millis(16 * step);
        let event = |phase, step: u64, timestamp| TouchEvent {
            timestamp: Some(timestamp),
            ..touch_event(TouchId(1), phase, 50., 400. - 16. * step as f32)
        };
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        recognizer.handle_event_at(&event(TouchPhase::Started, 0, sampled(0)), sampled(0));
        for step in 1..=6 {
            recognizer.handle_event_at(
                &event(TouchPhase::Moved, step, sampled(step)),
                sampled(step) + Duration::from_millis(1),
            );
        }
        recognizer.handle_event_at(
            &event(TouchPhase::Moved, 6, sampled(6) - Duration::from_millis(50)),
            sampled(6) + Duration::from_millis(1),
        );
        recognizer.handle_event_at(
            &event(TouchPhase::Ended, 6, sampled(6) + Duration::from_millis(1)),
            sampled(6) + Duration::from_millis(2),
        );

        let momentum = recognizer.momentum.as_ref().expect("the release flings");
        assert!(
            (momentum.speed - 1000.).abs() < 10.,
            "expected ≈1000 px/s, got {} px/s",
            momentum.speed
        );
    }

    #[test]
    fn a_hard_braking_swipe_does_not_fling_backwards() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        let touch = TouchId(1);

        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 300.), now);
        for (step, y) in [270., 245., 235., 232., 231.].into_iter().enumerate() {
            recognizer.handle_event_at(
                &touch_event(touch, TouchPhase::Moved, 100., y),
                now + Duration::from_millis((step as u64 + 1) * 10),
            );
        }
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 231.),
            now + Duration::from_millis(60),
        );

        assert!(!recognizer.has_momentum());
    }

    #[test]
    fn a_correction_right_after_the_newest_sample_does_not_fling() {
        // A slow drag down, one report every 50 ms. As the finger lifts, the
        // platform corrects the last position by 3 px, stamped 1 µs after it.
        let start = Instant::now();
        let touch = TouchId(1);
        let event = |phase, y, sampled_at| TouchEvent {
            timestamp: Some(sampled_at),
            ..touch_event(touch, phase, 50., y)
        };
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        recognizer.handle_event_at(&event(TouchPhase::Started, 200., start), start);
        let mut newest = start;
        for y in [206., 212., 218., 224., 230.] {
            newest += Duration::from_millis(50);
            recognizer.handle_event_at(&event(TouchPhase::Moved, y, newest), newest);
        }
        let correction = newest + Duration::from_micros(1);
        let released = newest + Duration::from_millis(8);
        recognizer.handle_event_at(&event(TouchPhase::Moved, 227., correction), released);
        recognizer.handle_event_at(&event(TouchPhase::Ended, 227., released), released);

        let speed = recognizer.momentum.as_ref().map(|momentum| momentum.speed);
        assert_eq!(speed, None);
    }

    #[test]
    fn samples_before_a_pause_do_not_contribute_velocity() {
        // Fast motion, then a hold longer than the stopped-finger gap, then
        // a slow nudge: only the motion after the pause describes the
        // release.
        let mut velocity_tracker = VelocityTracker::default();
        let start = Instant::now();
        velocity_tracker.push(start, point(px(0.), px(0.)));
        velocity_tracker.push(start + Duration::from_millis(16), point(px(0.), px(50.)));
        velocity_tracker.push(start + Duration::from_millis(80), point(px(0.), px(52.)));
        velocity_tracker.push(start + Duration::from_millis(96), point(px(0.), px(54.)));
        let velocity = velocity_tracker.velocity();
        assert!(
            velocity.y < 200.,
            "pre-pause motion leaked into the estimate: {} px/s",
            velocity.y
        );
    }

    #[test]
    fn claimed_touch_drag_emits_phased_stream_without_pan_or_tap() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        let now = Instant::now();
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 10., 20.), now);
        let Some(RecognizedTouchGesture::TouchDrag(started)) = recognizer.offer_touch_drag(touch)
        else {
            panic!("expected touch drag");
        };
        assert_eq!(started.phase, TouchPhase::Started);
        assert_eq!(started.start_position, point(px(10.), px(20.)));
        recognizer.resolve_touch_drag(true);

        let moved = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 40., 50.),
            now + Duration::from_millis(10),
        );
        let [RecognizedTouchGesture::TouchDrag(moved)] = moved.as_slice() else {
            panic!("expected moved touch drag, got {moved:?}");
        };
        assert_eq!(moved.phase, TouchPhase::Moved);
        assert_eq!(moved.position, point(px(40.), px(50.)));

        let ended = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 45., 55.),
            now + Duration::from_millis(20),
        );
        let [RecognizedTouchGesture::TouchDrag(ended)] = ended.as_slice() else {
            panic!("expected ended touch drag, got {ended:?}");
        };
        assert_eq!(ended.phase, TouchPhase::Ended);
        assert_eq!(ended.position, point(px(45.), px(55.)));
    }

    #[test]
    fn unclaimed_touch_drag_remains_a_pan_candidate() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        let now = Instant::now();
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 0., 0.), now);
        assert!(recognizer.offer_touch_drag(touch).is_some());
        recognizer.resolve_touch_drag(false);

        let moved = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 20., 0.),
            now + Duration::from_millis(10),
        );
        assert!(matches!(
            moved.as_slice(),
            [RecognizedTouchGesture::Scroll(ScrollEvent {
                touch_phase: TouchPhase::Started,
                ..
            })]
        ));
    }

    #[test]
    fn claimed_long_press_emits_phased_stream_without_tap() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        let now = Instant::now();
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 10., 20.), now);
        let Some(RecognizedTouchGesture::LongPress(started)) = recognizer.offer_long_press(touch)
        else {
            panic!("expected long press");
        };
        assert_eq!(started.phase, TouchPhase::Started);
        assert_eq!(started.start_position, point(px(10.), px(20.)));
        recognizer.resolve_long_press(true);

        let moved = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 12., 21.),
            now + Duration::from_millis(510),
        );
        let [RecognizedTouchGesture::LongPress(moved)] = moved.as_slice() else {
            panic!("expected moved long press, got {moved:?}");
        };
        assert_eq!(moved.phase, TouchPhase::Moved);

        let ended = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 12., 21.),
            now + Duration::from_millis(520),
        );
        let [RecognizedTouchGesture::LongPress(ended)] = ended.as_slice() else {
            panic!("expected ended long press, got {ended:?}");
        };
        assert_eq!(ended.phase, TouchPhase::Ended);
    }

    #[test]
    fn unclaimed_long_press_remains_a_tap_candidate() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        let now = Instant::now();
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 10., 20.), now);
        assert!(recognizer.offer_long_press(touch).is_some());
        recognizer.resolve_long_press(false);

        let ended = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 10., 20.),
            now + Duration::from_millis(510),
        );
        let [RecognizedTouchGesture::Tap { down, up }] = ended.as_slice() else {
            panic!("expected a click after an unclaimed long press");
        };
        let expected = if cfg!(any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "windows"
        )) {
            MouseButton::Right
        } else {
            MouseButton::Left
        };
        assert_eq!((down.button, up.button), (expected, expected));
        assert_eq!((down.click_count, up.click_count), (1, 1));
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "windows"))]
    fn unclaimed_long_press_separates_taps() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let now = Instant::now();
        for (index, button) in [MouseButton::Left, MouseButton::Right, MouseButton::Left]
            .into_iter()
            .enumerate()
        {
            let id = TouchId(index as u64);
            recognizer.handle_event_at(&touch_event(id, TouchPhase::Started, 0., 0.), now);
            if button == MouseButton::Right {
                assert!(recognizer.offer_long_press(id).is_some());
                recognizer.resolve_long_press(false);
            }
            let ended =
                recognizer.handle_event_at(&touch_event(id, TouchPhase::Ended, 0., 0.), now);
            let [RecognizedTouchGesture::Tap { down, up }] = ended.as_slice() else {
                panic!("expected a click");
            };
            assert_eq!((down.button, up.button), (button, button));
            assert_eq!((down.click_count, up.click_count), (1, 1));
        }
    }

    #[test]
    fn unclaimed_long_press_can_still_become_a_pan() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        let now = Instant::now();
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 0., 0.), now);
        assert!(recognizer.offer_long_press(touch).is_some());
        recognizer.resolve_long_press(false);

        let moved = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 20., 0.),
            now + Duration::from_millis(510),
        );
        assert!(matches!(
            moved.as_slice(),
            [RecognizedTouchGesture::Scroll(ScrollEvent {
                touch_phase: TouchPhase::Started,
                ..
            })]
        ));
    }

    #[test]
    fn long_press_offer_is_one_shot_and_specific_to_pending_touch() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        recognizer.handle_event(&touch_event(touch, TouchPhase::Started, 0., 0.));

        assert!(
            recognizer
                .handle_event(&touch_event(TouchId(2), TouchPhase::Moved, 20., 0.))
                .is_empty()
        );
        assert!(recognizer.offer_long_press(TouchId(2)).is_none());
        assert!(recognizer.offer_long_press(touch).is_some());
        assert!(recognizer.offer_long_press(touch).is_none());
    }

    #[test]
    fn long_press_cannot_be_offered_after_pending_touch_resolves() {
        for phase in [TouchPhase::Ended, TouchPhase::Cancelled, TouchPhase::Moved] {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let touch = TouchId(1);
            let now = Instant::now();
            recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 0., 0.), now);
            let position = if phase == TouchPhase::Moved { 20. } else { 0. };
            recognizer.handle_event_at(
                &touch_event(touch, phase, position, 0.),
                now + Duration::from_millis(10),
            );
            assert!(recognizer.offer_long_press(touch).is_none());
        }
    }

    #[test]
    fn claimed_long_press_emits_cancelled_for_its_touch_only() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let touch = TouchId(1);
        recognizer.handle_event(&touch_event(touch, TouchPhase::Started, 4., 5.));
        assert!(recognizer.offer_long_press(touch).is_some());
        recognizer.resolve_long_press(true);

        assert!(
            recognizer
                .handle_event(&touch_event(TouchId(2), TouchPhase::Cancelled, 9., 9.))
                .is_empty()
        );
        let cancelled = recognizer.handle_event(&touch_event(touch, TouchPhase::Cancelled, 6., 7.));
        let [RecognizedTouchGesture::LongPress(cancelled)] = cancelled.as_slice() else {
            panic!("expected cancelled long press, got {cancelled:?}");
        };
        assert_eq!(cancelled.phase, TouchPhase::Cancelled);
        assert_eq!(cancelled.start_position, point(px(4.), px(5.)));
        assert_eq!(cancelled.position, point(px(6.), px(7.)));
    }

    #[test]
    fn unrelated_touch_cannot_end_or_cancel_pending_touch() {
        for phase in [TouchPhase::Ended, TouchPhase::Cancelled] {
            let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
            let touch = TouchId(1);
            recognizer.handle_event(&touch_event(touch, TouchPhase::Started, 4., 5.));

            assert!(
                recognizer
                    .handle_event(&touch_event(TouchId(2), phase, 9., 9.))
                    .is_empty()
            );
            assert!(recognizer.offer_long_press(touch).is_some());
        }
    }

    #[test]
    fn prediction_past_the_fling_endpoint_leaves_no_momentum() {
        let physics = ScrollPhysics::android();
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning {
            scroll_physics: physics,
            ..GestureTuning::default()
        });
        let now = Instant::now();
        let touch = TouchId(1);
        recognizer.handle_event_at(&touch_event(touch, TouchPhase::Started, 100., 100.), now);

        let mut moved = touch_event(touch, TouchPhase::Moved, 100., 120.);
        moved.predicted_position = Some(point(px(100.), px(140.)));
        recognizer.handle_event_at(&moved, now + Duration::from_millis(16));
        recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Moved, 100., 128.),
            now + Duration::from_millis(32),
        );

        let recognized = recognizer.handle_event_at(
            &touch_event(touch, TouchPhase::Ended, 100., 128.),
            now + Duration::from_millis(40),
        );
        let [RecognizedTouchGesture::Scroll(scroll)] = recognized.as_slice() else {
            panic!("expected closing scroll, got {recognized:?}");
        };
        let distance = physics.fling_distance(125., physics.fling_duration(125.));
        assert!(distance > 0. && distance < 12.);
        let ScrollDelta::Pixels(delta) = scroll.delta else {
            panic!("touches scroll by pixels");
        };
        let correction = f32::from(delta.y);
        assert!(
            (correction - (distance - 12.)).abs() < 0.01,
            "unexpected release correction: {correction}"
        );
        assert!(!recognizer.has_momentum());
    }

    #[test]
    fn completed_touch_id_cannot_claim_replacement_touch() {
        let mut recognizer = TouchGestureRecognizer::new(GestureTuning::default());
        let completed_touch = TouchId(1);
        let replacement_touch = TouchId(2);
        recognizer.handle_event(&touch_event(completed_touch, TouchPhase::Started, 0., 0.));
        recognizer.handle_event(&touch_event(completed_touch, TouchPhase::Cancelled, 0., 0.));
        recognizer.handle_event(&touch_event(replacement_touch, TouchPhase::Started, 5., 5.));

        assert!(recognizer.offer_long_press(completed_touch).is_none());
        assert!(recognizer.offer_long_press(replacement_touch).is_some());
    }

    fn touch_event(id: TouchId, phase: TouchPhase, x: f32, y: f32) -> TouchEvent {
        TouchEvent {
            id,
            phase,
            position: point(px(x), px(y)),
            predicted_position: None,
            force: None,
            timestamp: None,
        }
    }
}
