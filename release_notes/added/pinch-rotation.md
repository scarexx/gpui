gpui: `PinchEvent::rotation` tells how far two fingers turned, so views can turn a picture with them: with a trackpad on
macOS, Wayland and X11, and on touchscreens. A turn without a zoom arrives as a `PinchEvent` with a `delta` of zero.
Direct Manipulation reports no angle, so `rotation` stays zero for a touchpad on Windows. Code that builds a `PinchEvent`
with every field named needs the new one.
