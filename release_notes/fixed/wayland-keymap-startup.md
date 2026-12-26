gpui_platform_linux: Fixed a Wayland startup crash when keyboard events arrive
before a usable keymap. GPUI ignores keystrokes until the keymap arrives and
preserves held modifiers.
