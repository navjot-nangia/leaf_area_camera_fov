# Leaf Area Camera

A small, mobile-first web app for estimating the area of leaves from photographs, collecting repeated scans in a session, and saving them on the current device.

## Open the app

The public PWA is deployed at:

<https://navjot-nangia.github.io/leaf_area_camera_fov/>

On Android/Chrome, use **Install app** when prompted. On iPhone/iPad, open the link in Safari, tap **Share**, then select **Add to Home Screen**.

## How it works

1. Open **Scan a leaf** or **Continue session**. Place one leaf on a clean, unmarked white sheet.
2. Select the sheet size (A4, US Letter, or custom dimensions).
3. Take a photo using the live camera or the device camera; Upload also accepts an existing image. Photograph the entire sheet from above.
4. The app detects the sheet, corrects perspective, separates the leaf from the white background, and reports leaf area in cm².
5. If automatic paper detection is inaccurate, tap the four paper corners manually. Review the green overlay and adjust the detection sensitivity before saving.
6. Choose **Save & scan next** to keep using the same reference paper for another leaf, or **Save & finish session** to complete the batch. The Scanned items tab groups saved leaves by session.
7. Expand any saved row to view its captured photo, overlay and physical measurements. Download individual images or export your measurement table as CSV.

Photos (scaled to a maximum of 1,600 pixels for the source image, and the measurement overlay) and measurements are saved together in IndexedDB; paper settings and the active session are remembered locally. No online account or upload is used. Browser storage is device-specific, can be cleared or evicted, and is not a cloud backup.

All image processing happens in the browser. Photos are not uploaded. The installed app shell also works offline.

## Run locally

Serve the repository with any static file server, then open `dist/index.html`. For example:

```bash
python3 -m http.server 8000 --directory dist
```

Then visit <http://localhost:8000>.

The camera picker and service worker require HTTPS in production; `localhost` is permitted for development.

## Test

```bash
npm test
```

## Measurement assumptions

- The sheet is flat and its full outline is visible.
- The leaf is flat, fully inside the sheet, and does not overlap the paper edge.
- The paper is plain and contrasts with the leaf.
- Strong shadows, glare, printed marks, and similarly colored surfaces can reduce accuracy.

This is an estimation tool. Validate it against a laboratory leaf-area meter before using measurements in research.

## Deployment

GitHub Actions tests the app and deploys the contents of `dist/` to GitHub Pages after every push to `main`.

## Interface design notes

The interface polish applies the [Unslop](https://github.com/heydamir/unslop/blob/main/skills/unslop/SKILL.md) methodology by Damir Sokolovsky, credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reference-sheet illustration is an original instructional diagram; it is not a captured photo or measured sample. The app continues to use actual source photos for measurements and history.
