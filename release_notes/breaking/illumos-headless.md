gpui_platform: Support headless applications on illumos. The `wayland` and
`x11` features don't build there. Exhaustive matches on `gpui::OperatingSystem`
must handle the new `Illumos` variant.
