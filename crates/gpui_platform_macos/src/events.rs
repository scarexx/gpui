use gpui::{
    Capslock, KeyDownEvent, KeyUpEvent, Keystroke, Modifiers, ModifiersChangedEvent, MouseButton,
    MouseDownEvent, MouseExitEvent, MouseMoveEvent, MousePressureEvent, MouseUpEvent,
    NavigationDirection, PinchEvent, Pixels, PlatformInput, PressureStage, Radians, ScrollDelta,
    ScrollEvent, ScrollSource, TouchPhase, degrees, point, px,
};

use crate::{
    LMGetKbdType, NSStringExt, TISCopyCurrentKeyboardLayoutInputSource, TISGetInputSourceProperty,
    UCKeyTranslate, kTISPropertyUnicodeKeyLayoutData,
};
use core_foundation::data::{CFDataGetBytePtr, CFDataRef};
use core_graphics::event::CGKeyCode;
use objc2::{msg_send, runtime::AnyObject};
use objc2_app_kit::{
    NSDeleteFunctionKey, NSDownArrowFunctionKey, NSEndFunctionKey, NSEvent, NSEventModifierFlags,
    NSEventPhase, NSEventType, NSF1FunctionKey, NSF2FunctionKey, NSF3FunctionKey, NSF4FunctionKey,
    NSF5FunctionKey, NSF6FunctionKey, NSF7FunctionKey, NSF8FunctionKey, NSF9FunctionKey,
    NSF10FunctionKey, NSF11FunctionKey, NSF12FunctionKey, NSF13FunctionKey, NSF14FunctionKey,
    NSF15FunctionKey, NSF16FunctionKey, NSF17FunctionKey, NSF18FunctionKey, NSF19FunctionKey,
    NSF20FunctionKey, NSF21FunctionKey, NSF22FunctionKey, NSF23FunctionKey, NSF24FunctionKey,
    NSF25FunctionKey, NSF26FunctionKey, NSF27FunctionKey, NSF28FunctionKey, NSF29FunctionKey,
    NSF30FunctionKey, NSF31FunctionKey, NSF32FunctionKey, NSF33FunctionKey, NSF34FunctionKey,
    NSF35FunctionKey, NSHelpFunctionKey, NSHomeFunctionKey, NSInsertFunctionKey,
    NSLeftArrowFunctionKey, NSMenuFunctionKey, NSModeSwitchFunctionKey, NSPageDownFunctionKey,
    NSPageUpFunctionKey, NSRightArrowFunctionKey, NSUpArrowFunctionKey,
};
use std::{borrow::Cow, ffi::c_void};

pub(crate) const ESCAPE_KEY: u16 = 0x1b;

const BACKSPACE_KEY: u32 = 0x7f;
const SPACE_KEY: u32 = b' ' as u32;
const ENTER_KEY: u32 = 0x0d;
const NUMPAD_ENTER_KEY: u32 = 0x03;
const TAB_KEY: u32 = 0x09;
const SHIFT_TAB_KEY: u32 = 0x19;

// `kVK_ContextualMenu` and `kVK_ANSI_KeypadClear`.
const MENU_KEY_CODE: u16 = 0x6e;
const KEYPAD_CLEAR_KEY_CODE: u16 = 0x47;

// Menu key equivalents use different character values than the ones NSEvent
// reports for the same physical keys.
//
// See https://developer.apple.com/documentation/appkit/nsmenuitem/keyequivalent#Discussion
const BACKSPACE_KEY_EQUIVALENT: u32 = 0x08;
const DELETE_KEY_EQUIVALENT: u32 = 0x7f;

pub(crate) fn key_to_menu_equivalent(key: &str) -> Cow<'_, str> {
    let code = match key {
        "space" => SPACE_KEY,
        "enter" => ENTER_KEY,
        "tab" => TAB_KEY,
        "backspace" => BACKSPACE_KEY_EQUIVALENT,
        "escape" => u32::from(ESCAPE_KEY),
        "up" => NSUpArrowFunctionKey,
        "down" => NSDownArrowFunctionKey,
        "left" => NSLeftArrowFunctionKey,
        "right" => NSRightArrowFunctionKey,
        "pageup" => NSPageUpFunctionKey,
        "pagedown" => NSPageDownFunctionKey,
        "home" => NSHomeFunctionKey,
        "end" => NSEndFunctionKey,
        "delete" => DELETE_KEY_EQUIVALENT,
        "insert" => NSHelpFunctionKey,
        "menu" => NSMenuFunctionKey,
        "f1" => NSF1FunctionKey,
        "f2" => NSF2FunctionKey,
        "f3" => NSF3FunctionKey,
        "f4" => NSF4FunctionKey,
        "f5" => NSF5FunctionKey,
        "f6" => NSF6FunctionKey,
        "f7" => NSF7FunctionKey,
        "f8" => NSF8FunctionKey,
        "f9" => NSF9FunctionKey,
        "f10" => NSF10FunctionKey,
        "f11" => NSF11FunctionKey,
        "f12" => NSF12FunctionKey,
        "f13" => NSF13FunctionKey,
        "f14" => NSF14FunctionKey,
        "f15" => NSF15FunctionKey,
        "f16" => NSF16FunctionKey,
        "f17" => NSF17FunctionKey,
        "f18" => NSF18FunctionKey,
        "f19" => NSF19FunctionKey,
        "f20" => NSF20FunctionKey,
        "f21" => NSF21FunctionKey,
        "f22" => NSF22FunctionKey,
        "f23" => NSF23FunctionKey,
        "f24" => NSF24FunctionKey,
        "f25" => NSF25FunctionKey,
        "f26" => NSF26FunctionKey,
        "f27" => NSF27FunctionKey,
        "f28" => NSF28FunctionKey,
        "f29" => NSF29FunctionKey,
        "f30" => NSF30FunctionKey,
        "f31" => NSF31FunctionKey,
        "f32" => NSF32FunctionKey,
        "f33" => NSF33FunctionKey,
        "f34" => NSF34FunctionKey,
        "f35" => NSF35FunctionKey,
        _ => return Cow::Borrowed(key),
    };
    Cow::Owned(String::from_utf16(&[code as u16]).unwrap())
}

/// The button that a drag reports while the buttons in `pressed` are held, one bit for each,
/// as in `NSEvent.pressedMouseButtons`. `None` if GPUI tracks none of them.
pub(crate) fn held_mouse_button(pressed: usize) -> Option<MouseButton> {
    [
        MouseButton::Left,
        MouseButton::Right,
        MouseButton::Middle,
        MouseButton::Navigate(NavigationDirection::Back),
        MouseButton::Navigate(NavigationDirection::Forward),
    ]
    .into_iter()
    .enumerate()
    .find_map(|(bit, button)| (pressed & (1 << bit) != 0).then_some(button))
}

fn read_modifiers(native_event: &NSEvent) -> Modifiers {
    let modifiers = native_event.modifierFlags();
    let control = modifiers.contains(NSEventModifierFlags::Control);
    let alt = modifiers.contains(NSEventModifierFlags::Option);
    let shift = modifiers.contains(NSEventModifierFlags::Shift);
    let command = modifiers.contains(NSEventModifierFlags::Command);
    let function = modifiers.contains(NSEventModifierFlags::Function);

    Modifiers {
        control,
        alt,
        shift,
        platform: command,
        function,
    }
}

fn touch_phase(phase: NSEventPhase) -> TouchPhase {
    match phase {
        NSEventPhase::MayBegin | NSEventPhase::Began => TouchPhase::Started,
        NSEventPhase::Ended => TouchPhase::Ended,
        NSEventPhase::Cancelled => TouchPhase::Cancelled,
        _ => TouchPhase::Moved,
    }
}

pub(crate) unsafe fn platform_input_from_native(
    native_event: *mut AnyObject,
    window_height: Option<Pixels>,
) -> Option<PlatformInput> {
    unsafe {
        let native_event = native_event.cast::<NSEvent>().as_ref()?;
        let event_type = native_event.r#type();

        // Filter out event types that aren't in the NSEventType enum.
        // See https://github.com/servo/cocoa-rs/issues/155#issuecomment-323482792 for details.
        match event_type.0 {
            0 | 21 | 32 | 33 | 35 | 36 | 37 => {
                return None;
            }
            _ => {}
        }

        match event_type {
            NSEventType::FlagsChanged => {
                Some(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                    modifiers: read_modifiers(native_event),
                    capslock: Capslock {
                        on: native_event
                            .modifierFlags()
                            .contains(NSEventModifierFlags::CapsLock),
                    },
                }))
            }
            NSEventType::KeyDown => Some(PlatformInput::KeyDown(KeyDownEvent {
                keystroke: parse_keystroke(native_event),
                is_held: native_event.isARepeat(),
                prefer_character_input: false,
            })),
            NSEventType::KeyUp => Some(PlatformInput::KeyUp(KeyUpEvent {
                keystroke: parse_keystroke(native_event),
            })),
            NSEventType::LeftMouseDown
            | NSEventType::RightMouseDown
            | NSEventType::OtherMouseDown => {
                let button = match native_event.buttonNumber() {
                    0 => MouseButton::Left,
                    1 => MouseButton::Right,
                    2 => MouseButton::Middle,
                    3 => MouseButton::Navigate(NavigationDirection::Back),
                    4 => MouseButton::Navigate(NavigationDirection::Forward),
                    // Other mouse buttons aren't tracked currently
                    _ => return None,
                };
                window_height.map(|window_height| {
                    PlatformInput::MouseDown(MouseDownEvent {
                        button,
                        position: point(
                            px(native_event.locationInWindow().x as f32),
                            // MacOS screen coordinates are relative to bottom left
                            window_height - px(native_event.locationInWindow().y as f32),
                        ),
                        modifiers: read_modifiers(native_event),
                        click_count: native_event.clickCount() as usize,
                        first_mouse: false,
                    })
                })
            }
            NSEventType::LeftMouseUp | NSEventType::RightMouseUp | NSEventType::OtherMouseUp => {
                let button = match native_event.buttonNumber() {
                    0 => MouseButton::Left,
                    1 => MouseButton::Right,
                    2 => MouseButton::Middle,
                    3 => MouseButton::Navigate(NavigationDirection::Back),
                    4 => MouseButton::Navigate(NavigationDirection::Forward),
                    // Other mouse buttons aren't tracked currently
                    _ => return None,
                };

                window_height.map(|window_height| {
                    PlatformInput::MouseUp(MouseUpEvent {
                        button,
                        position: point(
                            px(native_event.locationInWindow().x as f32),
                            window_height - px(native_event.locationInWindow().y as f32),
                        ),
                        modifiers: read_modifiers(native_event),
                        click_count: native_event.clickCount() as usize,
                    })
                })
            }
            NSEventType::Pressure => {
                let stage = native_event.stage();
                let pressure = native_event.pressure();

                window_height.map(|window_height| {
                    PlatformInput::MousePressure(MousePressureEvent {
                        stage: match stage {
                            1 => PressureStage::Normal,
                            2 => PressureStage::Force,
                            _ => PressureStage::Zero,
                        },
                        pressure,
                        modifiers: read_modifiers(native_event),
                        position: point(
                            px(native_event.locationInWindow().x as f32),
                            window_height - px(native_event.locationInWindow().y as f32),
                        ),
                    })
                })
            }
            // Some mice (like Logitech MX Master) send navigation buttons as swipe events
            NSEventType::Swipe => {
                let navigation_direction = match native_event.phase() {
                    NSEventPhase::Ended => match native_event.deltaX() {
                        x if x > 0.0 => Some(NavigationDirection::Back),
                        x if x < 0.0 => Some(NavigationDirection::Forward),
                        _ => return None,
                    },
                    _ => return None,
                };

                match navigation_direction {
                    Some(direction) => window_height.map(|window_height| {
                        PlatformInput::MouseDown(MouseDownEvent {
                            button: MouseButton::Navigate(direction),
                            position: point(
                                px(native_event.locationInWindow().x as f32),
                                window_height - px(native_event.locationInWindow().y as f32),
                            ),
                            modifiers: read_modifiers(native_event),
                            click_count: 1,
                            first_mouse: false,
                        })
                    }),
                    _ => None,
                }
            }
            NSEventType::Magnify | NSEventType::Rotate => window_height.map(|window_height| {
                let phase = touch_phase(native_event.phase());

                let (delta, rotation) = if event_type == NSEventType::Rotate {
                    // AppKit reports degrees counterclockwise.
                    (0., degrees(-native_event.rotation()))
                } else {
                    (native_event.magnification() as f32, Radians::default())
                };

                PlatformInput::Pinch(PinchEvent {
                    position: point(
                        px(native_event.locationInWindow().x as f32),
                        window_height - px(native_event.locationInWindow().y as f32),
                    ),
                    delta,
                    rotation,
                    modifiers: read_modifiers(native_event),
                    phase,
                })
            }),
            NSEventType::ScrollWheel => window_height.map(|window_height| {
                let phase = touch_phase(native_event.phase());

                let raw_data = point(
                    native_event.scrollingDeltaX() as f32,
                    native_event.scrollingDeltaY() as f32,
                );

                let delta = if native_event.hasPreciseScrollingDeltas() {
                    ScrollDelta::Pixels(raw_data.map(px))
                } else {
                    ScrollDelta::Lines(raw_data)
                };

                PlatformInput::Scroll(ScrollEvent {
                    position: point(
                        px(native_event.locationInWindow().x as f32),
                        window_height - px(native_event.locationInWindow().y as f32),
                    ),
                    delta,
                    touch_phase: phase,
                    modifiers: read_modifiers(native_event),
                    source: ScrollSource::Pointer,
                })
            }),
            NSEventType::LeftMouseDragged
            | NSEventType::RightMouseDragged
            | NSEventType::OtherMouseDragged => {
                let pressed_button = match native_event.buttonNumber() {
                    0 => Some(MouseButton::Left),
                    1 => Some(MouseButton::Right),
                    2 => Some(MouseButton::Middle),
                    3 => Some(MouseButton::Navigate(NavigationDirection::Back)),
                    4 => Some(MouseButton::Navigate(NavigationDirection::Forward)),
                    // Other mouse buttons aren't tracked currently, but the pointer still moves,
                    // and it may be dragging something with a button that is.
                    _ => held_mouse_button(NSEvent::pressedMouseButtons()),
                };

                window_height.map(|window_height| {
                    PlatformInput::MouseMove(MouseMoveEvent {
                        pressed_button,
                        position: point(
                            px(native_event.locationInWindow().x as f32),
                            window_height - px(native_event.locationInWindow().y as f32),
                        ),
                        modifiers: read_modifiers(native_event),
                    })
                })
            }
            NSEventType::MouseMoved => window_height.map(|window_height| {
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(
                        px(native_event.locationInWindow().x as f32),
                        window_height - px(native_event.locationInWindow().y as f32),
                    ),
                    pressed_button: None,
                    modifiers: read_modifiers(native_event),
                })
            }),
            NSEventType::MouseExited => window_height.map(|window_height| {
                PlatformInput::MouseExited(MouseExitEvent {
                    position: point(
                        px(native_event.locationInWindow().x as f32),
                        window_height - px(native_event.locationInWindow().y as f32),
                    ),

                    pressed_button: None,
                    modifiers: read_modifiers(native_event),
                })
            }),
            _ => None,
        }
    }
}

pub(super) fn parse_keystroke(native_event: &NSEvent) -> Keystroke {
    let first_char = unsafe {
        let characters: *mut AnyObject = msg_send![native_event, charactersIgnoringModifiers];
        characters.to_str().chars().next().map(u32::from)
    };
    let mut key_char = None;
    let modifiers = native_event.modifierFlags();

    let control = modifiers.contains(NSEventModifierFlags::Control);
    let alt = modifiers.contains(NSEventModifierFlags::Option);
    let mut shift = modifiers.contains(NSEventModifierFlags::Shift);
    let command = modifiers.contains(NSEventModifierFlags::Command);
    let function = modifiers.contains(NSEventModifierFlags::Function)
        && first_char
            .is_none_or(|ch| !(NSUpArrowFunctionKey..=NSModeSwitchFunctionKey).contains(&ch));

    #[allow(non_upper_case_globals)]
    let key = match first_char {
        Some(SPACE_KEY) => {
            if !control && !command && !function {
                key_char = Some(" ".to_string());
            }
            "space".to_string()
        }
        Some(TAB_KEY) => {
            if !control && !command && !function {
                key_char = Some("\t".to_string());
            }
            "tab".to_string()
        }
        Some(ENTER_KEY) | Some(NUMPAD_ENTER_KEY) => {
            if !control && !command && !function {
                key_char = Some("\n".to_string());
            }
            "enter".to_string()
        }
        Some(BACKSPACE_KEY) => "backspace".to_string(),
        Some(key) if key == u32::from(ESCAPE_KEY) => "escape".to_string(),
        Some(SHIFT_TAB_KEY) => "tab".to_string(),
        Some(NSUpArrowFunctionKey) => "up".to_string(),
        Some(NSDownArrowFunctionKey) => "down".to_string(),
        Some(NSLeftArrowFunctionKey) => "left".to_string(),
        Some(NSRightArrowFunctionKey) => "right".to_string(),
        Some(NSPageUpFunctionKey) => "pageup".to_string(),
        Some(NSPageDownFunctionKey) => "pagedown".to_string(),
        Some(NSHomeFunctionKey) => "home".to_string(),
        Some(NSEndFunctionKey) => "end".to_string(),
        Some(NSDeleteFunctionKey) => "delete".to_string(),
        // Apple keyboards send Help for Insert, others can send Insert.
        Some(NSHelpFunctionKey | NSInsertFunctionKey) => "insert".to_string(),
        Some(NSMenuFunctionKey) => "menu".to_string(),
        Some(NSF1FunctionKey) => "f1".to_string(),
        Some(NSF2FunctionKey) => "f2".to_string(),
        Some(NSF3FunctionKey) => "f3".to_string(),
        Some(NSF4FunctionKey) => "f4".to_string(),
        Some(NSF5FunctionKey) => "f5".to_string(),
        Some(NSF6FunctionKey) => "f6".to_string(),
        Some(NSF7FunctionKey) => "f7".to_string(),
        Some(NSF8FunctionKey) => "f8".to_string(),
        Some(NSF9FunctionKey) => "f9".to_string(),
        Some(NSF10FunctionKey) => "f10".to_string(),
        Some(NSF11FunctionKey) => "f11".to_string(),
        Some(NSF12FunctionKey) => "f12".to_string(),
        Some(NSF13FunctionKey) => "f13".to_string(),
        Some(NSF14FunctionKey) => "f14".to_string(),
        Some(NSF15FunctionKey) => "f15".to_string(),
        Some(NSF16FunctionKey) => "f16".to_string(),
        Some(NSF17FunctionKey) => "f17".to_string(),
        Some(NSF18FunctionKey) => "f18".to_string(),
        Some(NSF19FunctionKey) => "f19".to_string(),
        Some(NSF20FunctionKey) => "f20".to_string(),
        Some(NSF21FunctionKey) => "f21".to_string(),
        Some(NSF22FunctionKey) => "f22".to_string(),
        Some(NSF23FunctionKey) => "f23".to_string(),
        Some(NSF24FunctionKey) => "f24".to_string(),
        Some(NSF25FunctionKey) => "f25".to_string(),
        Some(NSF26FunctionKey) => "f26".to_string(),
        Some(NSF27FunctionKey) => "f27".to_string(),
        Some(NSF28FunctionKey) => "f28".to_string(),
        Some(NSF29FunctionKey) => "f29".to_string(),
        Some(NSF30FunctionKey) => "f30".to_string(),
        Some(NSF31FunctionKey) => "f31".to_string(),
        Some(NSF32FunctionKey) => "f32".to_string(),
        Some(NSF33FunctionKey) => "f33".to_string(),
        Some(NSF34FunctionKey) => "f34".to_string(),
        Some(NSF35FunctionKey) => "f35".to_string(),
        _ if native_event.keyCode() == MENU_KEY_CODE => "menu".to_string(),
        _ if native_event.keyCode() == KEYPAD_CLEAR_KEY_CODE => "clear".to_string(),
        _ => {
            // Cases to test when modifying this:
            //
            //           qwerty key | none | cmd   | cmd-shift
            // * Armenian         s | ս    | cmd-s | cmd-shift-s  (layout is non-ASCII, so we use cmd layout)
            // * Dvorak+QWERTY    s | o    | cmd-s | cmd-shift-s  (layout switches on cmd)
            // * Ukrainian+QWERTY s | с    | cmd-s | cmd-shift-s  (macOS reports cmd-s instead of cmd-S)
            // * Czech            7 | ý    | cmd-ý | cmd-7        (layout has shifted numbers)
            // * Norwegian        7 | 7    | cmd-7 | cmd-/        (macOS reports cmd-shift-7 instead of cmd-/)
            // * Russian          7 | 7    | cmd-7 | cmd-&        (shift-7 is . but when cmd is down, should use cmd layout)
            // * German QWERTZ    ; | ö    | cmd-ö | cmd-Ö        (the shift special case only applies to a-z)
            //
            let code = native_event.keyCode();
            let layout = CurrentKeyboardLayout::current();
            let chars = |mods| {
                layout
                    .as_ref()
                    .map(|layout| layout.chars(code, mods))
                    .unwrap_or_default()
            };
            let mut text_mods = NO_MOD;
            if !control && !command && !function {
                if shift {
                    text_mods |= SHIFT_MOD;
                }
                if alt {
                    text_mods |= OPTION_MOD;
                }
                if modifiers.contains(NSEventModifierFlags::CapsLock) {
                    text_mods |= CAPS_LOCK_MOD;
                }
                key_char = Some(chars(text_mods));
            }

            let command_layout = command
                || layout
                    .as_ref()
                    .is_some_and(CurrentKeyboardLayout::always_use_command_layout);
            layout_key(command_layout, &mut shift, |mods| {
                if mods == text_mods
                    && let Some(text) = &key_char
                {
                    return text.clone();
                }
                chars(mods)
            })
        }
    };

    if first_char == Some(SPACE_KEY) && alt && !control && !command && !function {
        key_char = native_event.characters().map(|text| text.to_string());
    }

    Keystroke {
        modifiers: Modifiers {
            control,
            alt,
            shift,
            platform: command,
            function,
        },
        key,
        key_char,
    }
}

fn layout_key(command_layout: bool, shift: &mut bool, chars: impl Fn(u32) -> String) -> String {
    let key = chars(if command_layout { CMD_MOD } else { NO_MOD });
    if !*shift || (!key.is_empty() && key.chars().all(|c| c.is_ascii_lowercase())) {
        return key;
    }

    let shifted = if command_layout {
        let shifted = chars(CMD_MOD | SHIFT_MOD);
        if shifted != key {
            shifted
        } else {
            // Some layouts report the same character with and without Shift under Command.
            let upper = key.to_ascii_uppercase();
            if upper != key {
                upper
            } else {
                chars(SHIFT_MOD)
            }
        }
    } else {
        chars(SHIFT_MOD)
    };
    if key.is_empty() && shifted.is_empty() {
        return key;
    }

    *shift = false;
    shifted
}

const NO_MOD: u32 = 0;
const CMD_MOD: u32 = 1;
const SHIFT_MOD: u32 = 2;
const CAPS_LOCK_MOD: u32 = 4;
const OPTION_MOD: u32 = 8;

struct CurrentKeyboardLayout {
    source: *mut AnyObject,
    data: *const c_void,
    keyboard_type: u32,
}

impl Drop for CurrentKeyboardLayout {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.source, release];
        }
    }
}

impl CurrentKeyboardLayout {
    fn current() -> Option<Self> {
        // The copied input source owns the layout bytes for this keystroke.
        unsafe {
            let keyboard_type = u32::from(LMGetKbdType());
            let source = TISCopyCurrentKeyboardLayoutInputSource();
            if source.is_null() {
                return None;
            }
            let layout_data = TISGetInputSourceProperty(
                source,
                kTISPropertyUnicodeKeyLayoutData as *const c_void,
            ) as CFDataRef;
            if layout_data.is_null() {
                let _: () = msg_send![source, release];
                return None;
            }
            Some(Self {
                source,
                data: CFDataGetBytePtr(layout_data).cast(),
                keyboard_type,
            })
        }
    }

    fn always_use_command_layout(&self) -> bool {
        !self.is_ascii(0, NO_MOD) && self.is_ascii(0, CMD_MOD)
    }

    fn is_ascii(&self, code: CGKeyCode, modifiers: u32) -> bool {
        let mut buffer = [0; 4];
        let len = self.translate(code, modifiers, &mut buffer);
        utf16_decodes_as_ascii(&buffer[..len])
    }

    fn chars(&self, code: CGKeyCode, modifiers: u32) -> String {
        let mut buffer = [0; 4];
        let len = self.translate(code, modifiers, &mut buffer);
        String::from_utf16(&buffer[..len]).unwrap_or_default()
    }

    fn translate(&self, code: CGKeyCode, modifiers: u32, buffer: &mut [u16; 4]) -> usize {
        // Values from: https://github.com/phracker/MacOSX-SDKs/blob/master/MacOSX10.6.sdk/System/Library/Frameworks/Carbon.framework/Versions/A/Frameworks/HIToolbox.framework/Versions/A/Headers/Events.h#L126
        // shifted >> 8 for UCKeyTranslate
        const CG_SPACE_KEY: u16 = 49;
        // https://github.com/phracker/MacOSX-SDKs/blob/master/MacOSX10.6.sdk/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/CarbonCore.framework/Versions/A/Headers/UnicodeUtilities.h#L278
        #[allow(non_upper_case_globals)]
        const kUCKeyActionDown: u16 = 0;
        #[allow(non_upper_case_globals)]
        const kUCKeyTranslateNoDeadKeysMask: u32 = 0;

        let mut dead_key_state = 0;
        let mut buffer_size = 0;
        for key in [code, CG_SPACE_KEY] {
            unsafe {
                UCKeyTranslate(
                    self.data,
                    key,
                    kUCKeyActionDown,
                    modifiers,
                    self.keyboard_type,
                    kUCKeyTranslateNoDeadKeysMask,
                    &mut dead_key_state,
                    buffer.len(),
                    &mut buffer_size,
                    buffer.as_mut_ptr(),
                );
            }
            if dead_key_state == 0 {
                break;
            }
        }
        buffer_size
    }
}

fn utf16_decodes_as_ascii(units: &[u16]) -> bool {
    // Invalid UTF-16 yields an empty string in chars(), which is ASCII.
    units.iter().all(|&unit| unit < 0x80)
        || char::decode_utf16(units.iter().copied()).any(|ch| ch.is_err())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{KeyBinding, NoAction};
    use objc2_core_graphics::{CGEvent, CGEventField, CGEventType, CGScrollEventUnit};

    #[test]
    fn scroll_reports_every_gesture_phase() {
        // The values of `CGScrollPhase`.
        for (scroll_phase, expected) in [
            (128, TouchPhase::Started),
            (1, TouchPhase::Started),
            (2, TouchPhase::Moved),
            (4, TouchPhase::Ended),
            (8, TouchPhase::Cancelled),
        ] {
            let event =
                CGEvent::new_scroll_wheel_event2(None, CGScrollEventUnit::Pixel, 2, 0, 0, 0)
                    .unwrap();
            CGEvent::set_integer_value_field(
                Some(&event),
                CGEventField::ScrollWheelEventScrollPhase,
                scroll_phase,
            );
            let event = NSEvent::eventWithCGEvent(&event).unwrap();
            // SAFETY: `event` is a live `NSEvent` for the whole call.
            let input = unsafe {
                platform_input_from_native(
                    Retained::as_ptr(&event).cast_mut().cast(),
                    Some(px(100.)),
                )
            };
            let Some(PlatformInput::Scroll(scroll)) = input else {
                panic!("expected a scroll event");
            };
            assert_eq!(scroll.touch_phase, expected, "phase {scroll_phase}");
        }
    }

    #[test]
    fn a_turn_without_a_zoom_is_a_clockwise_pinch() {
        // `CGEventTypes.h` doesn't name the type and the fields of gestures.
        const GESTURE: CGEventType = CGEventType(29);
        const KIND: CGEventField = CGEventField(110);
        const AMOUNT: CGEventField = CGEventField(113);
        const PHASE: CGEventField = CGEventField(132);
        const TURN: i64 = 5;
        const ZOOM: i64 = 8;

        for (kind, amount, delta, rotation) in [
            (TURN, 12.5, 0., degrees(-12.5)),
            (TURN, -90., 0., degrees(90.)),
            (ZOOM, 0.25, 0.25, degrees(0.)),
        ] {
            for (phase, expected) in [
                (1, TouchPhase::Started),
                (2, TouchPhase::Moved),
                (4, TouchPhase::Ended),
                (8, TouchPhase::Cancelled),
            ] {
                let event = CGEvent::new(None).unwrap();
                CGEvent::set_type(Some(&event), GESTURE);
                CGEvent::set_integer_value_field(Some(&event), KIND, kind);
                CGEvent::set_integer_value_field(Some(&event), PHASE, phase);
                CGEvent::set_double_value_field(Some(&event), AMOUNT, amount);
                let event = NSEvent::eventWithCGEvent(&event).unwrap();
                // SAFETY: `event` is a live `NSEvent` for the whole call.
                let input = unsafe {
                    platform_input_from_native(
                        Retained::as_ptr(&event).cast_mut().cast(),
                        Some(px(100.)),
                    )
                };
                let Some(PlatformInput::Pinch(pinch)) = input else {
                    panic!("expected a pinch");
                };
                assert_eq!(pinch.phase, expected, "phase {phase}");
                assert_eq!((pinch.delta, pinch.rotation), (delta, rotation));
            }
        }
    }

    use objc2::{class, rc::Retained};
    use objc2_foundation::{NSPoint, NSString};

    fn chars_for_modified_key(code: CGKeyCode, modifiers: u32) -> String {
        CurrentKeyboardLayout::current()
            .map(|layout| layout.chars(code, modifiers))
            .unwrap_or_default()
    }

    #[test]
    fn layout_probe_matches_decoded_text() {
        for units in [
            &[][..],
            &[65, 90],
            &[0xe9],
            &[0xd83d, 0xde00],
            &[65, 0xd800],
            &[0xdc00],
        ] {
            assert_eq!(
                utf16_decodes_as_ascii(units),
                String::from_utf16(units).unwrap_or_default().is_ascii()
            );
        }
    }

    fn key_event(
        code: u16,
        flags: NSEventModifierFlags,
        text: &str,
        ignoring: &str,
    ) -> Retained<NSEvent> {
        let characters = NSString::from_str(text);
        let characters_ignoring_modifiers = NSString::from_str(ignoring);
        // SAFETY: The arguments match the method's signature, and the strings outlive the call.
        let event: Option<Retained<NSEvent>> = unsafe {
            msg_send![
                class!(NSEvent),
                keyEventWithType: NSEventType::KeyDown,
                location: NSPoint::new(0., 0.),
                modifierFlags: flags,
                timestamp: 0f64,
                windowNumber: 0isize,
                context: None::<&AnyObject>,
                characters: &*characters,
                charactersIgnoringModifiers: &*characters_ignoring_modifiers,
                isARepeat: false,
                keyCode: code
            ]
        };
        event.expect("AppKit creates a key event")
    }

    #[test]
    fn key_char_follows_caps_lock() {
        use NSEventModifierFlags as Flags;
        let expected_key = parse_keystroke(&key_event(0, Flags::empty(), "a", "a")).key;
        for (flags, mods) in [
            (Flags::empty(), NO_MOD),
            (Flags::Shift, SHIFT_MOD),
            (Flags::Option, OPTION_MOD),
        ] {
            let stroke = parse_keystroke(&key_event(0, flags, "a", "a"));
            assert_eq!(stroke.key_char, Some(chars_for_modified_key(0, mods)));
        }
        for flags in [Flags::Command, Flags::Command | Flags::Shift] {
            let stroke = parse_keystroke(&key_event(0, flags, "a", "a"));
            let mut shift = flags.contains(Flags::Shift);
            let key = layout_key(true, &mut shift, |mods| chars_for_modified_key(0, mods));
            assert_eq!(stroke.key, key);
            assert_eq!(stroke.key_char, None);
            assert_eq!(stroke.modifiers.shift, shift);
        }
        let enter = parse_keystroke(&key_event(36, Flags::empty(), "\r", "\r"));
        assert_eq!(enter.key, "enter");
        assert_eq!(enter.key_char.as_deref(), Some("\n"));

        let keystroke = parse_keystroke(&key_event(0, NSEventModifierFlags::CapsLock, "A", "a"));

        assert_eq!(keystroke.key, expected_key);
        // Key code 0 is the A key on the runner's layout.
        assert_eq!(
            keystroke.key_char,
            Some(chars_for_modified_key(0, SHIFT_MOD))
        );

        let expected = chars_for_modified_key(0, NO_MOD);
        for character in ["\u{1000D}", "\u{10020}"] {
            let stroke = parse_keystroke(&key_event(0, Flags::empty(), character, character));
            assert_eq!(stroke.key, expected_key);
            assert_eq!(stroke.key_char, Some(expected.clone()));
        }

        let stroke = parse_keystroke(&key_event(0, Flags::Function, "\u{1F700}", "\u{1F700}"));
        assert_eq!(stroke.key, expected_key);
        assert_eq!(stroke.key_char, None);
        assert!(stroke.modifiers.function);
    }

    #[test]
    fn modified_whitespace_keys_have_no_key_char() {
        use NSEventModifierFlags as Flags;

        for (flags, code, text, ignoring, key) in [
            (Flags::Command, 36, "\r", "\r", "enter"),
            (Flags::Control, 49, " ", " ", "space"),
            (Flags::Control, 48, "\t", "\t", "tab"),
            (Flags::Function, 49, " ", " ", "space"),
        ] {
            let stroke = parse_keystroke(&key_event(code, flags, text, ignoring));
            assert_eq!(stroke.key, key);
            assert_eq!(stroke.key_char, None);
            assert_eq!(stroke.modifiers.control, flags.contains(Flags::Control));
            assert_eq!(stroke.modifiers.platform, flags.contains(Flags::Command));
            assert_eq!(stroke.modifiers.function, flags.contains(Flags::Function));
        }

        for (flags, code, text, key_char, key) in [
            (Flags::empty(), 49, " ", " ", "space"),
            (Flags::empty(), 48, "\t", "\t", "tab"),
            (Flags::empty(), 36, "\r", "\n", "enter"),
            (Flags::Shift, 36, "\r", "\n", "enter"),
        ] {
            let stroke = parse_keystroke(&key_event(code, flags, text, text));
            assert_eq!(stroke.key, key);
            assert_eq!(stroke.key_char.as_deref(), Some(key_char));
        }
    }

    #[test]
    fn command_shift_respects_the_layout() {
        const CMD_SHIFT: u32 = CMD_MOD | SHIFT_MOD;
        for (cmd, both, shifted, expected, keep_shift) in [
            ("s", "s", "С", "s", true),
            ("7", "7", "/", "/", false),
            ("7", "&", ".", "&", false),
            ("ö", "Ö", "Ö", "Ö", false),
        ] {
            let mut shift = true;
            let key = layout_key(true, &mut shift, |mods| match mods {
                CMD_MOD => cmd.into(),
                SHIFT_MOD => shifted.into(),
                CMD_SHIFT => both.into(),
                _ => panic!("unexpected modifier mask {mods}"),
            });
            assert_eq!((key.as_str(), shift), (expected, keep_shift));
        }
    }

    #[test]
    fn empty_unshifted_key_uses_shifted_layout() {
        const CMD_SHIFT: u32 = CMD_MOD | SHIFT_MOD;

        for (command_layout, both, shifted, expected, keep_shift) in [
            (false, "", "A", "A", false),
            (true, "Ö", ".", "Ö", false),
            (true, "", "Ö", "Ö", false),
            (false, "", "", "", true),
            (true, "", "", "", true),
        ] {
            let mut shift = true;
            let key = layout_key(command_layout, &mut shift, |mods| match mods {
                NO_MOD if !command_layout => String::new(),
                CMD_MOD if command_layout => String::new(),
                CMD_SHIFT if command_layout => both.into(),
                SHIFT_MOD => shifted.into(),
                _ => panic!("unexpected modifier mask {mods}"),
            });
            assert_eq!((key.as_str(), shift), (expected, keep_shift));
        }
    }

    #[test]
    fn menu_key_equivalents_for_enter_and_tab() {
        let cases = [
            ("cmd-enter", "\r"),
            ("cmd-shift-enter", "\r"),
            ("ctrl-tab", "\t"),
        ];
        let equivalents = cases.map(|(shortcut, _)| {
            let binding = KeyBinding::new(shortcut, NoAction, None);
            key_to_menu_equivalent(binding.keystrokes()[0].key()).into_owned()
        });

        assert_eq!(equivalents, cases.map(|(_, expected)| expected));
    }

    #[test]
    fn option_space_keeps_the_character_from_appkit() {
        use NSEventModifierFlags as Flags;
        use objc2_foundation::{NSPoint, NSString};

        for (flags, text) in [
            (Flags::Option, "\u{a0}"),
            (Flags::Option | Flags::Shift, "\u{a0}"),
            (Flags::Option, " "),
        ] {
            let event = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
                NSEventType::KeyDown, NSPoint::new(0., 0.), flags, 0., 0, None,
                &NSString::from_str(text), &NSString::from_str(" "), true, 49,
            ).unwrap();
            let stroke = parse_keystroke(&event);
            assert_eq!(stroke.key, "space");
            assert!(stroke.modifiers.alt);
            assert_eq!(stroke.modifiers.shift, flags.contains(Flags::Shift));
            assert_eq!(stroke.key_char.as_deref(), Some(text));
        }
    }

    #[test]
    fn function_characters_for_insert_and_menu_keep_their_shortcuts() {
        use NSEventModifierFlags as Flags;
        use objc2_foundation::{NSPoint, NSString};

        assert_eq!(key_to_menu_equivalent("menu"), "\u{f735}");
        for (character, code, modifier, expected) in [
            (NSHelpFunctionKey, 114, Flags::Shift, "insert"),
            (NSInsertFunctionKey, 114, Flags::Shift, "insert"),
            (NSInsertFunctionKey, 114, Flags::Control, "insert"),
            (NSMenuFunctionKey, 0, Flags::empty(), "menu"),
        ] {
            let text = NSString::from_str(&char::from_u32(character).unwrap().to_string());
            for kind in [NSEventType::KeyDown, NSEventType::KeyUp] {
                let event = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
                    kind, NSPoint::new(0., 0.), Flags::Function | modifier, 0., 0, None, &text, &text, false, code,
                ).unwrap();
                let stroke = parse_keystroke(&event);
                assert_eq!(stroke.key, expected, "character {character:#x}");
                assert_eq!(stroke.key_char, None);
                assert_eq!(stroke.modifiers.shift, modifier.contains(Flags::Shift));
                assert_eq!(stroke.modifiers.control, modifier.contains(Flags::Control));
                assert!(!stroke.modifiers.function);
            }
        }
    }
}
