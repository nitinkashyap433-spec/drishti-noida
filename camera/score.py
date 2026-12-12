def roi_pixels(frame, roi):
    h, w = frame.shape[:2]
    if roi is None:
        return 0, 0, w, h
    return int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)



def score_frame(frame, roi=None, prompt="smoke"):
    # returns (reading, mask). mask is the plume inside the box, or None if the frame was skipped.
    x0, y0, x1, y1 = roi_pixels(frame, roi)
    view = frame[y0:y1, x0:x1]
    lum = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = dict(status="day", plume="none", area=0.0, opacity=np.nan, dark_share=np.nan, ringelmann=np.nan)
    if np.median(lum[: max(1, lum.shape[0] // 2)]) < NIGHT_LEVEL:
        r["status"] = "too dark"
        return r, None

    mask = smoke_map(view, prompt) > THRESHOLD
    r["area"] = float(mask.mean())
    if r["area"] < MIN_AREA:
        return r, mask

    m8 = mask.astype(np.uint8)
    k = max(5, int(0.04 * max(mask.shape))) | 1
    near = cv2.dilate(m8, np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(m8, np.ones((k, k), np.uint8)) > 0) & (near == 0)   # background just around the plume
    if ring.sum() < 50:
        r["plume"] = "unclear"          # plume fills the view, nothing to compare it with
        return r, mask
    bg = float(np.median(lum[ring]))
    px = lum[mask]
    dark = px < bg
    r["dark_share"] = float(dark.mean())
    if r["dark_share"] > 0.6:
        r["opacity"] = float(np.clip(1 - px[dark] / max(bg, 1.0), 0, 1).mean())
        if r["opacity"] < FAINT_LEVEL:
            r["plume"] = "faint plume"          # found, but barely darker than the sky behind it
        else:
            r["plume"] = "dark smoke"
            r["ringelmann"] = int(5 * r["opacity"] + 0.5)
    elif r["dark_share"] < 0.4:
        lift = float(np.clip((px[~dark] - bg) / max(255.0 - bg, 1.0), 0, 1).mean())
        r["plume"] = "faint plume" if lift < FAINT_LEVEL else "white plume"
    else:
        r["plume"] = "mixed"
    return r, mask


