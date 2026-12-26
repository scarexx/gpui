gpui: Windows on Linux and Windows take files that the source of a drag
doesn't have on disk, such as an attachment of a mail or a file in an archive.
They are written to a temporary folder after the drop and reach `on_drop` as
`ExternalPaths`. An archive manager can deliver other paths than the ones that
were dragged over the window.
