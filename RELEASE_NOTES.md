**New: photo management**
- **Move to Trash**: press `Delete` (or right-click) to move the selected photos to the system Trash after a confirmation. *Delete N rejected* in the library panel clears out a culled shoot in one go. Photos can be restored from the Trash.
- **Move and copy** photos to any folder, **rename** a photo, and **create folders**, all from the right-click menu.
- **Folder tree**: subfolders (date folders too) are listed under each library folder. Right-click a folder to open it in your file manager, make a folder inside it, or move the selected photos into it.
- A photo always moves, copies, renames or gets deleted together with its RAW+JPEG partner, `.ps.json` sidecars and `.xmp`, and nothing is ever overwritten. File work runs in the background, so the window stays responsive.
- `Backspace` still rejects, like before.

**Also in this release** (from 0.4.1)
- No more freezes or "not responding" on big folders: saving happens in the background.
- Smooth while thumbnails load, memory kept in check with full-size RAW files.
- Faster AI cull (6 requests at a time, smaller uploads, no Gemini "thinking").
- Crash log at `~/.cache/stillscraft/crash.log` (Windows: `%LOCALAPPDATA%\stillscraft\crash.log`).

**Downloads**
- Windows: `stillscraft-windows-x86_64.zip`
- Fedora / openSUSE / RHEL: `.rpm`
- Ubuntu / Debian: `.deb`
- Any Linux: `stillscraft-linux-x86_64.tar.gz`
