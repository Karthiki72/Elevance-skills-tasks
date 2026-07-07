"""
main.py  —  Entry point for the Multi-Person Drowsiness Detection System.

Usage:
    python main.py            # Launch the GUI (default)
    python main.py --cli image path/to/image.jpg
    python main.py --cli video path/to/video.mp4
    python main.py --cli webcam
"""

import argparse
import os
import sys
import yaml

# ── Ensure project root is on path ───────────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

with open(os.path.join(_ROOT, "configs", "config.yaml")) as f:
    CFG = yaml.safe_load(f)




def run_cli(mode: str, source):
    import cv2
    from inference.pipeline import InferencePipeline
    from utils.video_utils import get_video_writer, get_video_properties, save_image
    from utils.logger import get_logger

    log = get_logger("cli")
    pipeline = InferencePipeline(CFG)

    if mode == "image":
        frame = cv2.imread(source)
        if frame is None:
            log.error(f"Cannot read image: {source}")
            sys.exit(1)
        result = pipeline.process_frame(frame)
        out_path = "outputs/images/cli_output.jpg"
        save_image(result.annotated_frame, out_path)
        log.info(
            f"Done — people={result.total_people}  "
            f"sleeping={result.total_sleeping}  saved={out_path}"
        )

    elif mode in ("video", "webcam"):
        cap_source = 0 if mode == "webcam" else source
        cap  = cv2.VideoCapture(cap_source)
        props = get_video_properties(cap_source)

        out_path = "outputs/videos/cli_output.mp4"
        writer   = get_video_writer(out_path, props["fps"] or 25,
                                    props["width"], props["height"])
        log.info("Processing… press Ctrl+C to stop.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                result = pipeline.process_frame(frame)
                writer.write(result.annotated_frame)
                cv2.imshow("Drowsiness Detection", result.annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()
            log.info(f"Video saved → {out_path}")




def main():
    parser = argparse.ArgumentParser(
        description="Multi-Person Drowsiness Detection System"
    )
    parser.add_argument(
        "--cli", nargs="+", metavar=("MODE", "SOURCE"),
        help="Run headless: --cli image <path> | --cli video <path> | --cli webcam"
    )
    args = parser.parse_args()

    if args.cli:
        mode   = args.cli[0]
        source = args.cli[1] if len(args.cli) > 1 else 0
        run_cli(mode, source)
    else:
        # GUI mode
        from gui.main_window import run_app
        run_app()


if __name__ == "__main__":
    main()
