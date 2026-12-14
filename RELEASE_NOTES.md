**Stability and speed**
- **No more freezes on big folders.** Ratings, flags, smart cull, Process folder and AI cull results are saved in the background. Before, every save waited for the disk on the main window, so on large folders the app stopped responding and the desktop offered to force-quit it.
- **Smooth while thumbnails load.** Bursts, duplicates and people are recalculated every second or two instead of on every frame, and adding a folder reads its sidecars in the background.
- **Memory stays in check.** Process folder, exports and edited thumbnails decode only as many full-size RAW files at once as your RAM allows.
- **Sort into date folders** no longer re-checks every file on every frame, and it waits for pending saves before it moves anything.
- **Faster AI cull.** Sends 6 requests at a time instead of 2, uploads 768 px previews (one image tile for Gemini, which is faster and cheaper), turns off Gemini's slow "thinking" for culling, and Jev judges every frame of a burst at once. Your existing settings are upgraded automatically.
- **Crash log.** If something still goes wrong, the details are written to `~/.cache/stillscraft/crash.log` (Windows: `%LOCALAPPDATA%\stillscraft\crash.log`). One bad photo no longer stops Process folder or AI cull.

**Downloads**
- Windows: `stillscraft-windows-x86_64.zip`
- Fedora / openSUSE / RHEL: `.rpm`
- Ubuntu / Debian: `.deb`
- Any Linux: `stillscraft-linux-x86_64.tar.gz`
