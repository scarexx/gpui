gpui_platform_macos: Show `%` in a system notification's body as written,
instead of letting macOS read it as a format escape. If your app writes `%%`
to show one `%`, change it to `%`.
