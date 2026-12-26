gpui_renderer_wgpu: Join the texture reclaim threads when the atlas is dropped. They could still use the graphics driver while the app quit, which could crash it.
