# Usage guide
1. **Upload**: click *Upload images* or drag files onto the page (png, jpg, webp, bmp, gif; 15 MB max each). Bad files are skipped with a clear message; the rest still upload.
2. **Search**: type a description (`sunset`, `mountain`, `ocean`, `green trees`, `stars at night`). Each result shows a match bar. *Show everything* resets.
3. **Edit**: click an image.
   - Adjust: sliders with live preview, one-click looks, rotate/flip/crop/resize.
   - Describe: plain English such as `brighter and more contrast`, `vintage look`, `rotate left`.
   - Versions: every edit is a new version; *Restore* brings one back (history is never deleted).
   - Caption: add your own searchable caption; re-indexed instantly.
4. **Download** the current version as PNG, or delete the image.

Troubleshooting: no results -> use simpler words or add a caption, or `POST /api/reindex`. Port busy -> `PORT=5001 python run.py`.
