**Fixed**
- **Jev through OpenRouter** no longer fails with "model does not exist". Model names are fixed up (`jev-1.14` becomes `typesafe/jev-1.14`), an unknown or retired name falls back to the current Jev, and a Jev model chosen under *OpenAI-compatible* is sent to OpenRouter's Decisions API, since Jev is not a chat model. *List models* now finds Jev's decision models.
- Process folder could lose category keywords when auto edit ran on the same photo.
- Sorting into date folders now also moves the `.ps.json.bak` backups.

**New**
- **Auto with AI** in Develop and Process folder: Gemini, any OpenAI-compatible model, or Jev decides which way each setting should go, and the algorithms set the amounts.
- **Test connection** button in AI settings.
- **Content tags** (Process folder): the AI lists what is in each photo (dog, beach, night sky…) as keywords you can search and filter, also written to XMP.
- **Dates** panel: photos by month and day. Click a day to cull, edit or process only that day. *Date, newest first* sort.
- **Collections** and **smart collections** (saved filters). Right-click a collection to add or remove the selected photos.

**Downloads**
- Windows: `stillscraft-windows-x86_64.zip`
- Fedora / openSUSE / RHEL: `.rpm`
- Ubuntu / Debian: `.deb`
- Any Linux: `stillscraft-linux-x86_64.tar.gz`
