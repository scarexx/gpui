gpui_platform_macos: Don't set the cursor again when AppKit re-evaluates
cursor rectangles and the cursor is already showing. With a customized pointer
color or size, each set took several milliseconds, which slowed frames while
native views moved.
