import copy
import json
import math
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

import cv2
import imageio_ffmpeg
from flask import (
    Flask,
    Request as FlaskRequest,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from counter import empty_counts, process_video


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
PREVIEW_DIR = BASE_DIR / "previews"
CONFIG_DIR = BASE_DIR / "configs"
RESULT_DIR = BASE_DIR / "results"
TEMP_DIR = BASE_DIR / "temp"

for folder in (
    UPLOAD_DIR, PREVIEW_DIR, CONFIG_DIR, RESULT_DIR, TEMP_DIR
):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MODEL_IMAGE_SIZE = 960
MODEL_CONFIDENCE = 0.20


class LocalUploadRequest(FlaskRequest):
    def _get_file_stream(
        self,
        total_content_length,
        content_type,
        filename=None,
        content_length=None,
    ):
        return tempfile.SpooledTemporaryFile(
            max_size=1024 * 1024,
            mode="wb+",
            dir=str(TEMP_DIR),
        )


app = Flask(__name__)
app.request_class = LocalUploadRequest
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

jobs = {}
condition = threading.Condition()
conversion_lock = threading.Lock()
active_job = None


def valid_id(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{32}", value) is not None
    )


def remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        app.logger.warning("Không xóa được: %s", path)


def first_frame(path):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def convert_video(source, destination):
    executable = imageio_ffmpeg.get_ffmpeg_exe()

    scale_filter = (
        "scale="
        "w='if(gte(iw,ih),min(854,iw),min(480,iw))':"
        "h='if(gte(iw,ih),min(480,ih),min(854,ih))':"
        "force_original_aspect_ratio=decrease:"
        "force_divisible_by=2,setsar=1"
    )

    command = [
        executable,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-i", str(source),
        "-map", "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf", scale_filter,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "25",
        "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough",
        "-map_metadata", "-1",
        "-metadata:s:v:0", "rotate=0",
        "-movflags", "+faststart",
        str(destination),
    ]

    print("Đang chuyển video về bản nhẹ…", flush=True)

    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        ),
    )

    if result.returncode != 0:
        app.logger.error("FFmpeg: %s", result.stderr[-6000:])
        raise ValueError(
            "Không chuyển được video. Xem lỗi trong terminal."
        )

    if (
        not destination.is_file()
        or destination.stat().st_size == 0
    ):
        raise ValueError("Video sau chuyển đổi bị trống.")

    frame = first_frame(destination)

    if frame is None:
        raise ValueError("Không đọc được video sau chuyển đổi.")

    print(
        f"Chuyển xong: {frame.shape[1]} x {frame.shape[0]}",
        flush=True,
    )
    return frame


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    if not conversion_lock.acquire(blocking=False):
        return render_template(
            "index.html",
            error="Đang chuyển video khác. Vui lòng đợi.",
        ), 409

    created_paths = []

    try:
        with condition:
            if active_job is not None:
                return render_template(
                    "index.html",
                    error=(
                        "Hãy đợi lượt đếm hiện tại hoàn thành. "
                        "Nếu đang tạm dừng, nhấn Tiếp tục."
                    ),
                ), 409

        video = request.files.get("video")

        if video is None or not video.filename:
            return render_template(
                "index.html", error="Bạn chưa chọn video."
            )

        extension = Path(video.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            return render_template(
                "index.html",
                error="Chọn video MP4, AVI, MOV hoặc MKV.",
            )

        video_id = uuid4().hex
        source = UPLOAD_DIR / f"{video_id}_original{extension}"
        destination = UPLOAD_DIR / f"{video_id}.mp4"
        preview_path = PREVIEW_DIR / f"{video_id}.jpg"
        metadata_path = CONFIG_DIR / f"{video_id}.meta.json"

        created_paths = [
            source, destination, preview_path, metadata_path
        ]

        video.save(str(source))
        frame = convert_video(source, destination)

        ok, encoded = cv2.imencode(".jpg", frame)

        if not ok:
            raise ValueError("Không tạo được ảnh xem trước.")

        preview_path.write_bytes(encoded.tobytes())

        metadata = {
            "video_file": destination.name,
            "video_name": video.filename,
            "width": frame.shape[1],
            "height": frame.shape[0],
            "optimized": True,
        }

        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        remove_file(source)

        return render_template(
            "index.html",
            video_id=video_id,
            video_name=video.filename,
            preview_name=preview_path.name,
            initial_lines=None,
        )

    except (OSError, RuntimeError, cv2.error, ValueError) as error:
        app.logger.exception("Lỗi tải hoặc chuyển video")

        for path in created_paths:
            remove_file(path)

        return render_template(
            "index.html", error=str(error)
        )

    finally:
        conversion_lock.release()


@app.route("/video/<video_id>")
def reopen(video_id):
    if not valid_id(video_id):
        return "Mã video không hợp lệ.", 404

    try:
        metadata = json.loads(
            (CONFIG_DIR / f"{video_id}.meta.json").read_text(
                encoding="utf-8"
            )
        )
        config_path = CONFIG_DIR / f"{video_id}.json"
        lines = None

        if config_path.exists():
            lines = json.loads(
                config_path.read_text(encoding="utf-8")
            )["lines"]

    except (OSError, ValueError, KeyError):
        return "Không tìm thấy video. Tải video lên lại.", 404

    return render_template(
        "index.html",
        video_id=video_id,
        video_name=metadata["video_name"],
        preview_name=f"{video_id}.jpg",
        initial_lines=lines,
    )


@app.route("/previews/<filename>")
def preview(filename):
    return send_from_directory(str(PREVIEW_DIR), filename)


@app.route("/save-lines", methods=["POST"])
def save_lines():
    data = request.get_json(silent=True)

    if (
        not isinstance(data, dict)
        or not valid_id(data.get("video_id"))
    ):
        return jsonify(error="Mã video không hợp lệ."), 400

    video_id = data["video_id"]

    try:
        metadata = json.loads(
            (CONFIG_DIR / f"{video_id}.meta.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return jsonify(error="Không tìm thấy video."), 404

    lines = data.get("lines")

    if not isinstance(lines, dict) or not any(
        isinstance(lines.get(name), dict)
        for name in ("in", "out")
    ):
        return jsonify(
            error="Vẽ ít nhất một đường IN hoặc OUT."
        ), 400

    validated = {}

    for name in ("in", "out"):
        line = lines.get(name)

        if line is None:
            continue

        if not isinstance(line, dict):
            return jsonify(error="Đường vẽ không hợp lệ."), 400

        points = {}

        for endpoint in ("a", "b"):
            point = line.get(endpoint)

            if not isinstance(point, dict):
                return jsonify(error="Điểm vẽ không hợp lệ."), 400

            x, y = point.get("x"), point.get("y")

            if (
                type(x) not in (int, float)
                or type(y) not in (int, float)
                or not math.isfinite(x)
                or not math.isfinite(y)
                or not 0 <= x < metadata["width"]
                or not 0 <= y < metadata["height"]
            ):
                return jsonify(error="Điểm vẽ nằm ngoài ảnh."), 400

            points[endpoint] = {"x": x, "y": y}

        a, b = points["a"], points["b"]

        if math.hypot(b["x"] - a["x"], b["y"] - a["y"]) < 10:
            return jsonify(error="Hai điểm quá gần nhau."), 400

        direction = line.get("direction")

        if type(direction) is not int or direction not in (-1, 1):
            return jsonify(error="Hướng đếm không hợp lệ."), 400

        validated[name] = {
            **points,
            "direction": direction,
        }

    config = {
        "video_id": video_id,
        "video_file": metadata["video_file"],
        "width": metadata["width"],
        "height": metadata["height"],
        "lines": validated,
        "model": "yolo26s.pt",
        "imgsz": MODEL_IMAGE_SIZE,
        "conf": MODEL_CONFIDENCE,
    }

    with condition:
        if active_job is not None:
            return jsonify(
                error="Đợi lượt đếm hiện tại hoàn thành."
            ), 409

        try:
            (CONFIG_DIR / f"{video_id}.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            return jsonify(error="Không lưu được cấu hình."), 500

    return jsonify(message="Đã lưu cấu hình đường đếm.")


def worker(job_id, config):
    global active_job

    output_dir = RESULT_DIR / job_id

    def report(**changes):
        with condition:
            job = jobs[job_id]
            job.update(copy.deepcopy(changes))

            if "preview" in changes:
                job["sequence"] += 1

            if (
                job["status"] == "running"
                and job["pause_requested"]
                and not job["paused"]
            ):
                job["message"] = (
                    "Đang tạm dừng sau khung hiện tại…"
                )

            condition.notify_all()

    def wait_if_paused():
        pause_started = None

        with condition:
            job = jobs[job_id]

            while job["pause_requested"]:
                if pause_started is None:
                    pause_started = time.perf_counter()

                job["paused"] = True
                job["message"] = (
                    f"Đã tạm dừng tại khung {job['frame']}."
                )
                condition.notify_all()
                condition.wait()

            job["paused"] = False

            if pause_started is not None:
                job["message"] = "Đang tiếp tục xử lý…"

            condition.notify_all()

        return (
            0.0 if pause_started is None
            else time.perf_counter() - pause_started
        )

    try:
        result = process_video(
            config,
            BASE_DIR,
            output_dir,
            report,
            wait_if_paused=wait_if_paused,
        )
        report(
            **result,
            status="done",
            message="Đã xử lý xong.",
        )

    except Exception as error:
        app.logger.exception("Xử lý video thất bại")
        report(
            status="error",
            message=f"Xử lý thất bại: {error}",
        )

    finally:
        with condition:
            job = jobs[job_id]
            job["pause_requested"] = False
            job["paused"] = False

            snapshot = copy.deepcopy({
                key: value
                for key, value in job.items()
                if key not in ("preview", "sequence")
            })

            active_job = None
            condition.notify_all()

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "summary.json").write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            app.logger.exception("Không lưu được thống kê")


@app.route("/start", methods=["POST"])
def start():
    global active_job

    data = request.get_json(silent=True)

    if (
        not isinstance(data, dict)
        or not valid_id(data.get("video_id"))
    ):
        return jsonify(error="Mã video không hợp lệ."), 400

    with condition:
        if active_job is not None:
            return jsonify(
                error="Đang có một lượt đếm chưa hoàn thành."
            ), 409

        try:
            config = json.loads(
                (CONFIG_DIR / f"{data['video_id']}.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return jsonify(
                error="Hãy lưu cấu hình đường đếm trước."
            ), 400

        if not config.get("lines"):
            return jsonify(
                error="Cần ít nhất một đường IN hoặc OUT."
            ), 400

        job_id = uuid4().hex
        jobs[job_id] = {
            "status": "running",
            "message": "Đang chuẩn bị…",
            "frame": 0,
            "total": 0,
            "counts": empty_counts(),
            "processing_fps": 0,
            "device": "",
            "sequence": 0,
            "pause_requested": False,
            "paused": False,
        }
        active_job = job_id

    try:
        threading.Thread(
            target=worker,
            args=(job_id, config),
            daemon=True,
        ).start()
    except Exception:
        with condition:
            active_job = None
            jobs.pop(job_id, None)
            condition.notify_all()

        return jsonify(error="Không khởi động được xử lý."), 500

    return jsonify(job_id=job_id)


@app.route("/control/<job_id>", methods=["POST"])
def control_job(job_id):
    if not valid_id(job_id):
        return jsonify(error="Mã xử lý không hợp lệ."), 400

    data = request.get_json(silent=True)

    if (
        not isinstance(data, dict)
        or data.get("action") not in ("pause", "resume")
    ):
        return jsonify(error="Thao tác không hợp lệ."), 400

    with condition:
        job = jobs.get(job_id)

        if job is None:
            return jsonify(error="Không tìm thấy lượt xử lý."), 404

        if job["status"] != "running":
            return jsonify(error="Lượt xử lý đã kết thúc."), 409

        job["pause_requested"] = data["action"] == "pause"

        if job["pause_requested"]:
            if not job["paused"]:
                job["message"] = (
                    "Đang tạm dừng sau khung hiện tại…"
                )
        else:
            job["message"] = "Đang tiếp tục xử lý…"

        condition.notify_all()

        return jsonify(
            message=job["message"],
            pause_requested=job["pause_requested"],
            paused=job["paused"],
        )


@app.route("/status/<job_id>")
def status(job_id):
    if not valid_id(job_id):
        return jsonify(error="Mã xử lý không hợp lệ."), 404

    with condition:
        job = jobs.get(job_id)
        snapshot = (
            copy.deepcopy({
                key: value
                for key, value in job.items()
                if key not in ("preview", "sequence")
            })
            if job is not None else None
        )

    if snapshot is None:
        try:
            snapshot = json.loads(
                (RESULT_DIR / job_id / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return jsonify(
                error="Không tìm thấy lượt xử lý. Hãy chạy lại."
            ), 404

    return jsonify(snapshot)


@app.route("/live/<job_id>")
def live(job_id):
    if not valid_id(job_id):
        return "Mã xử lý không hợp lệ.", 404

    with condition:
        if job_id not in jobs:
            return "Không tìm thấy lượt xử lý.", 404

    def generate():
        last_sequence = -1

        while True:
            with condition:
                condition.wait_for(
                    lambda: (
                        job_id not in jobs
                        or jobs[job_id]["sequence"] != last_sequence
                        or jobs[job_id]["status"] != "running"
                    ),
                    timeout=1,
                )

                job = jobs.get(job_id)
                if job is None:
                    return

                sequence = job["sequence"]
                image = job.get("preview")
                finished = job["status"] in ("done", "error")
                send_image = (
                    image is not None
                    and sequence != last_sequence
                )
                last_sequence = sequence

            if send_image:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(image)).encode("ascii")
                    + b"\r\n\r\n"
                    + image
                    + b"\r\n"
                )

            if finished:
                return

    return Response(
        generate(),
        content_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/download/<job_id>/<filename>")
def download(job_id, filename):
    if (
        not valid_id(job_id)
        or filename not in {"counts.csv", "events.csv"}
    ):
        return "Không tìm thấy tệp.", 404

    with condition:
        job = jobs.get(job_id)
        done = job is not None and job["status"] == "done"

    if job is None:
        try:
            summary = json.loads(
                (RESULT_DIR / job_id / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            done = summary["status"] == "done"
        except (OSError, ValueError, KeyError):
            done = False

    if not done:
        return "Kết quả chưa hoàn thành.", 409

    return send_from_directory(
        str(RESULT_DIR / job_id),
        filename,
        as_attachment=True,
    )


@app.errorhandler(413)
def too_large(error):
    if request.path != "/":
        return jsonify(error="Dữ liệu gửi lên quá lớn."), 413

    return render_template(
        "index.html",
        error="Video vượt quá dung lượng 500 MB.",
    ), 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
    )