**New**
- **Auto edit** in Develop:
  - *Auto* is fully algorithmic and needs no key or internet. It measures the photo and sets exposure, white balance, highlights, shadows, whites, blacks, contrast, vibrance and clarity.
  - *Auto with Jev*: Jev looks at the photo and decides which settings to change and in which direction. The algorithms then work out how far to move each one from measurements of the image.
- **Jev through OpenRouter**: in AI cull settings, choose Jev and then OpenRouter, and paste your OpenRouter key (`typesafe/jev-1.14` by default). The TypeSafe API is still available.

**Improved**
- AI cull retries when the provider is busy or rate-limited (HTTP 429, 5xx, or 402 while other requests are in flight), and waits as the provider asks.
- When you really are out of credits, AI cull stops with one clear message instead of failing every photo. Photos judged so far are kept.
- AI cull runs 2 requests at a time by default (adjustable in settings).

**Downloads**
- Windows: `stillscraft-windows-x86_64.zip`
- Fedora / openSUSE / RHEL: `.rpm`
- Ubuntu / Debian: `.deb`
- Any Linux: `stillscraft-linux-x86_64.tar.gz`
