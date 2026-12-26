gpui: `FileDropEvent` has the new variants `PromiseEntered` and `PromiseSubmit`
for files that are written after the drop. Handle them where you match the
event exhaustively. Elements that use `ExternalPaths` need no change.
