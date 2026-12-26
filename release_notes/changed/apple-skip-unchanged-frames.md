gpui_platform_macos, gpui_platform_ios, gpui_renderer_metal: Leave the screen
alone when a rebuilt scene looks exactly like the one already on it, matching
the Linux and Windows backends. `MacWindow::draw_if_changed` and
`IosWindow::draw_if_changed` return `DrawOutcome::Unchanged` without acquiring
a Metal drawable, encoding a command buffer, or keeping the display link awake
for an extra tick.
