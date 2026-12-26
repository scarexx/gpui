gpui_platform_linux: Fix a scaling error in X11 pointer event positions. GPUI
divided XInput2's 16.16 fixed-point coordinates by 65535 instead of 65536, so a
pointer at 60 px was reported at about 60.0009 px.
