"""TrayCount 1.4.4 example: a video file, or camera frames one at a time.
    python example.py path/to/video.mp4 [expected_count] -> shows live preview, prints counts, writes overlay.mp4
"""
import base64
import os
import sys
import cv2
from traycount import TrayCounter

_ID_CHANGE_TYPES = {"swapped", "rematched", "new", "back"}


def main():
    if len(sys.argv) < 2:
        print("Usage: python example.py <path_to_video_or_camera_id> [expected_duck_count]")
        sys.exit(1)

    video_arg = sys.argv[1]
    source = int(video_arg) if video_arg.isdigit() else video_arg
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else None

    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "config.yaml")
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(script_dir), "config", "config.yaml")

    tc = TrayCounter(config_path)
    print("Loading models onto GPU...")
    tc.load_model()
    print("Models loaded successfully.")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        tc.unload_model()
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Starting session with fps={fps:.2f}, expected_duck_count={expected}")
    tc.reset(fps=fps)

    window_name = "TrayCount 1.4.4 - Live Preview (Space: Pause/Resume | 'q': Quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    out = None
    output_video_path = os.path.join(script_dir, "overlay.mp4")
    event_thumbs_dir = os.path.join(script_dir, "event_thumbs")

    print("\nRunning inference... (Press Space to pause/resume, 'q' or 'ESC' to quit)\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            r = tc.process_frame(frame, expected_duck_count=expected)

            id_events = r.get("id_events") or []
            thumbs_str = f" | Thumbs: {list(r['thumbnails'].keys())}" if r.get("thumbnails") else ""
            ev_list = [f"{ev.get('type')}:{ev.get('ids')}" for ev in id_events]
            events_str = f" | Events: {ev_list}" if ev_list else ""

            print(
                f"Frame {r['frame_index']:4d} | Status: {r['status']:7s} | Reasons: {r['reasons']} | "
                f"Expected: {r['expected_duck_count']} | Ducks: {r['counts']['ducks'] if r['counts'] else '-'} | "
                f"Missing: {r['missing_ids']} | MissingOther: {r.get('missing_other_ids', [])} | "
                f"Added: {r.get('added_ids', [])} | Excess: {r['excess_ids']} | Other: {r['other_ids']}"
                f"{events_str}{thumbs_str} | {r['latency_ms']['total']} ms ({r['fps']} FPS)"
            )
            templates = tc.templates()
            for ev in id_events:
                ev_frame = ev.get("frame_index", r["frame_index"])
                ev_type = ev.get("type")
                tag = "ID CHANGED" if ev_type in _ID_CHANGE_TYPES else f"ID {str(ev_type).upper()}"
                ev_thumbs = ev.get("thumbnails") or {}
                print(
                    f"  >>> [{tag}] frame={ev_frame} "
                    f"type={ev_type} ids={ev.get('ids')} thumb_ids={list(ev_thumbs.keys())}"
                )
                for tid, b64_val in ev_thumbs.items():
                    if not b64_val:
                        continue
                    os.makedirs(event_thumbs_dir, exist_ok=True)
                    thumb_file = os.path.join(event_thumbs_dir, f"f{ev_frame}_{ev_type}_id{tid}.jpg")
                    try:
                        with open(thumb_file, "wb") as fh:
                            fh.write(base64.b64decode(b64_val))
                    except Exception:
                        thumb_file = templates.get(int(tid), {}).get("path") or "<decode failed>"
                    tpl_path = templates.get(int(tid), {}).get("path")
                    print(
                        f"      [THUMB] id=#{tid} bytes_b64={len(b64_val)} "
                        f"event_img={thumb_file}" + (f" template_img={tpl_path}" if tpl_path else "")
                    )

            pic = tc.draw(frame)
            if out is None:
                out = cv2.VideoWriter(
                    output_video_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    pic.shape[1::-1],
                )
            out.write(pic)

            cv2.imshow(window_name, pic)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                print("\n[PAUSED] Press Space in the video window to resume, or 'q'/'ESC' to quit.")
                while True:
                    cv2.imshow(window_name, pic)
                    pkey = cv2.waitKey(30) & 0xFF
                    if pkey == ord(" "):
                        print("[RESUMED]\n")
                        break
                    if pkey == ord("q") or pkey == 27:
                        key = ord("q")
                        break
            if key == ord("q") or key == 27:
                print("\nPreview stopped by user.")
                break
    finally:
        cap.release()
        if out is not None:
            out.release()
            print(f"\nOverlay video saved to: {output_video_path}")
        cv2.destroyAllWindows()

    print("\nTemplates collected:")
    for i, tp in tc.templates().items():
        print(f"  Toy #{i:02d} ({tp['kind']}) -> {tp.get('path', 'in-memory')}")

    tc.unload_model()
    print("Done. GPU memory freed.")


if __name__ == "__main__":
    main()
