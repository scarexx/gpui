#![cfg(target_os = "macos")]
//! macOS platform implementation for GPUI.
//!
//! macOS screens have a y axis that goes up from the bottom of the screen and
//! an origin at the bottom left of the main display.

mod display;
mod display_link;
#[cfg(test)]
mod drag_event_tests;
mod drag_picture;
mod drawable_request;
mod events;
mod keyboard;
mod pasteboard;
mod quick_look;
mod system_notifications;
mod system_symbol;

use gpui_renderer_metal as renderer;

/// The CoreText text system, for code that needs one without a [`MacPlatform`], which can only
/// be created on the main thread.
#[cfg(feature = "font-kit")]
pub use gpui_platform_apple::AppleTextSystem;

pub mod metal_renderer {
    pub use gpui_renderer_metal::SurfaceBounds;

    #[cfg(any(test, feature = "headless-renderer"))]
    pub use gpui_renderer_metal::MetalHeadlessRenderer;
}

mod platform;
mod window;
mod window_appearance;

use objc2::{
    Encode, Encoding, RefEncode,
    rc::Retained,
    runtime::{AnyObject, Bool},
};
use objc2_foundation::{NSNotFound, NSString, NSUInteger};
use std::{ffi::CStr, ops::Range};

pub(crate) use display::*;
pub(crate) use display_link::*;
pub(crate) use gpui_platform_apple::{AppleActivity, AppleDispatcher, main_thread_marker};
pub(crate) use keyboard::*;
pub(crate) use platform::*;
pub(crate) use window::*;

pub use platform::MacPlatform;
pub use system_symbol::{SystemSymbol, system_symbol};

trait BoolExt {
    fn to_objc(self) -> Bool;
}

impl BoolExt for bool {
    fn to_objc(self) -> Bool {
        Bool::new(self)
    }
}

trait NSStringExt {
    unsafe fn to_str(&self) -> &str;
}

impl NSStringExt for *mut AnyObject {
    unsafe fn to_str(&self) -> &str {
        unsafe {
            let Some(string) = self.cast::<NSString>().as_ref() else {
                return "";
            };
            let cstr = string.UTF8String();
            if cstr.is_null() {
                ""
            } else {
                CStr::from_ptr(cstr).to_str().unwrap()
            }
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct NSRange {
    location: NSUInteger,
    length: NSUInteger,
}

impl NSRange {
    fn invalid() -> Self {
        Self {
            location: NSNotFound as NSUInteger,
            length: 0,
        }
    }

    fn is_valid(&self) -> bool {
        self.location != NSNotFound as NSUInteger
    }

    fn to_range(self) -> Option<Range<usize>> {
        if self.is_valid() {
            let start = self.location;
            let end = start.checked_add(self.length)?;
            Some(start..end)
        } else {
            None
        }
    }
}

impl From<Range<usize>> for NSRange {
    fn from(range: Range<usize>) -> Self {
        NSRange {
            location: range.start as NSUInteger,
            length: range.len() as NSUInteger,
        }
    }
}

unsafe impl Encode for NSRange {
    const ENCODING: Encoding = objc2_foundation::NSRange::ENCODING;
}

unsafe impl RefEncode for NSRange {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

fn ns_string(string: &str) -> *mut AnyObject {
    Retained::autorelease_ptr(NSString::from_str(string)).cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_method_ranges_must_have_a_representable_end() {
        let range = |location, length| NSRange { location, length }.to_range();
        assert_eq!(range(3, usize::MAX), None);
        assert_eq!(range(usize::MAX, 1), None);
        assert_eq!(NSRange::invalid().to_range(), None);
        assert_eq!(range(3, 0), Some(3..3));
        assert_eq!(range(3, 2), Some(3..5));
        assert_eq!(range(3, usize::MAX - 3), Some(3..usize::MAX));
    }
}
