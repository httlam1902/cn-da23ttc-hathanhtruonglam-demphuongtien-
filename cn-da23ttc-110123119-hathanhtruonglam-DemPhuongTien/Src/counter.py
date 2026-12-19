import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    7: "truck",
}


def empty_counts():
    return {
        name: {label: 0 for label in CLASS_NAMES.values()}
        for name in ("in", "out")
    }


def vehicle_point(box):
    return ((box[0] + box[2]) / 2, box[3])


def signed_distance(point, line):
    a, b = line["a"], line["b"]
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]

    return (
        dx * (point[1] - a["y"])
        - dy * (point[0] - a["x"])
    ) / math.hypot(dx, dy)


def crosses_segment(previous, current, line):
    d1 = signed_distance(previous, line)
    d2 = signed_distance(current, line)

    if d1 * d2 > 0 or abs(d1 - d2) < 1e-9:
        return False

    ratio = d1 / (d1 - d2)
    if not 0 <= ratio <= 1:
        return False

    x = previous[0] + ratio * (current[0] - previous[0])
    y = previous[1] + ratio * (current[1] - previous[1])

    a, b = line["a"], line["b"]
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]

    position = (
        (x - a["x"]) * dx + (y - a["y"]) * dy
    ) / (dx * dx + dy * dy)

    return 0 <= position <= 1


def box_iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area2 = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


class ShortTermCounter:
    def __init__(self, lines, max_gap=5, deadband=4):
        self.lines = lines
        self.max_gap = max_gap
        self.deadband = deadband
        self.items = {}
        self.next_id = 1
        self.counts = empty_counts()

    def _match(self, detections, frame_number):
        ids = list(self.items)

        if not ids or not detections:
            return {}

        n, m = len(ids), len(detections)
        costs = np.full((n, m), 1e6)

        for row, key in enumerate(ids):
            item = self.items[key]
            gap = frame_number - item["frame"]
            old = item["box"]

            width = max(1, old[2] - old[0])
            height = max(1, old[3] - old[1])
            vx, vy = item["velocity"]

            predicted = [
                old[0] + vx * gap,
                old[1] + vy * gap,
                old[2] + vx * gap,
                old[3] + vy * gap,
            ]

            gate = max(
                12, min(65, 0.30 * math.hypot(width, height))
            )

            for column, detection in enumerate(detections):
                if detection["cls"] != item["cls"]:
                    continue

                box = detection["box"]
                new_width = max(1, box[2] - box[0])
                new_height = max(1, box[3] - box[1])

                if not (
                    0.65 <= new_width / width <= 1.55
                    and 0.65 <= new_height / height <= 1.55
                ):
                    continue

                distance = math.dist(
                    vehicle_point(box), vehicle_point(predicted)
                )
                overlap = box_iou(predicted, box)

                if distance > gate or overlap < 0.10:
                    continue

                costs[row, column] = (
                    0.55 * distance / gate
                    + 0.45 * (1 - overlap)
                )

        for row in range(n):
            choices = np.sort(costs[row][costs[row] < 0.75])
            if len(choices) > 1 and choices[1] - choices[0] < 0.08:
                costs[row, :] = 1e6

        for column in range(m):
            choices = np.sort(
                costs[:, column][costs[:, column] < 0.75]
            )
            if len(choices) > 1 and choices[1] - choices[0] < 0.08:
                costs[:, column] = 1e6

        padded = np.full((n, m + n), 0.75)
        padded[:, :m] = costs
        rows, columns = linear_sum_assignment(padded)

        return {
            int(column): ids[int(row)]
            for row, column in zip(rows, columns)
            if column < m and costs[row, column] < 0.75
        }

    def _direction_ok(self, history, line):
        samples = history[-8:]
        if len(samples) < 4:
            return False

        frames = np.array(
            [sample[0] for sample in samples], dtype=float
        )
        distances = np.array([
            signed_distance(sample[1], line)
            for sample in samples
        ])

        frames -= frames.mean()
        denominator = float(np.dot(frames, frames))

        if denominator <= 0:
            return False

        slope = float(
            np.dot(frames, distances - distances.mean())
            / denominator
        )

        direction = line["direction"]
        increments = np.diff(distances) * direction

        return (
            slope * direction >= 0.25
            and np.mean(increments >= -0.5) >= 0.7
        )

    def _check_line(
        self, item, name, line, point, frame_number, label
    ):
        distance = signed_distance(point, line)
        height = max(1, item["box"][3] - item["box"][1])
        band = max(self.deadband, min(8, 0.035 * height))

        side = (
            1 if distance > band
            else -1 if distance < -band
            else 0
        )

        state = item["lines"].setdefault(name, {
            "side": 0,
            "candidate": 0,
            "streak": 0,
            "anchor": None,
        })

        if side == 0:
            state["candidate"] = 0
            state["streak"] = 0
            return None

        if state["candidate"] == side:
            state["streak"] += 1
        else:
            state["candidate"] = side
            state["streak"] = 1

        if state["side"] == side:
            state["anchor"] = point
            return None

        if state["streak"] < 3:
            return None

        old_side = state["side"]
        anchor = state["anchor"]
        state["side"] = side
        state["anchor"] = point

        if (
            old_side == 0
            or anchor is None
            or side != line["direction"]
        ):
            return None

        movement = abs(
            distance - signed_distance(anchor, line)
        )

        if (
            item["hits"] < 6
            or movement < 2 * band
            or not crosses_segment(anchor, point, line)
            or not self._direction_ok(item["history"], line)
        ):
            return None

        self.counts[name][label] += 1

        print(
            f"COUNT frame={frame_number} id={item['id']} "
            f"line={name} class={label}",
            flush=True,
        )

        return {
            "frame": frame_number,
            "line": name,
            "class": label,
        }

    def update(self, detections, frame_number):
        self.items = {
            key: item
            for key, item in self.items.items()
            if frame_number - item["frame"] <= self.max_gap
        }

        matches = self._match(detections, frame_number)
        visible, events = [], []

        for index, detection in enumerate(detections):
            box = list(detection["box"])
            class_id = detection["cls"]

            if class_id not in CLASS_NAMES:
                continue

            key = matches.get(index)
            raw_point = vehicle_point(box)

            if key is None:
                key = self.next_id
                self.next_id += 1

                item = {
                    "id": key,
                    "cls": class_id,
                    "box": box,
                    "frame": frame_number,
                    "velocity": (0.0, 0.0),
                    "point": raw_point,
                    "history": [],
                    "hits": 0,
                    "lines": {},
                }
                self.items[key] = item

            else:
                item = self.items[key]
                gap = frame_number - item["frame"]
                old_point = vehicle_point(item["box"])

                measured = (
                    (raw_point[0] - old_point[0]) / gap,
                    (raw_point[1] - old_point[1]) / gap,
                )

                item["velocity"] = tuple(
                    0.5 * old + 0.5 * new
                    for old, new in zip(item["velocity"], measured)
                )

                if gap > 1:
                    item["lines"] = {}
                    item["history"] = []
                    item["hits"] = 0
                    item["point"] = raw_point
                else:
                    item["point"] = tuple(
                        0.65 * new + 0.35 * old
                        for new, old in zip(raw_point, item["point"])
                    )

            item["box"] = box
            item["frame"] = frame_number
            item["hits"] += 1
            item["history"].append((frame_number, item["point"]))
            item["history"] = item["history"][-12:]

            label = CLASS_NAMES[class_id]

            for name, line in self.lines.items():
                event = self._check_line(
                    item, name, line, item["point"],
                    frame_number, label,
                )
                if event is not None:
                    events.append(event)

            visible.append((box, label))

        return visible, events


def draw_lines(frame, lines):
    for name, line in lines.items():
        color = (70, 220, 40) if name == "in" else (40, 40, 240)
        a, b = line["a"], line["b"]

        cv2.line(
            frame,
            (round(a["x"]), round(a["y"])),
            (round(b["x"]), round(b["y"])),
            color, 3,
        )

        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        length = math.hypot(dx, dy)
        nx = -dy / length * line["direction"]
        ny = dx / length * line["direction"]
        mx, my = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2

        cv2.arrowedLine(
            frame,
            (round(mx - nx * 30), round(my - ny * 30)),
            (round(mx + nx * 30), round(my + ny * 30)),
            color, 3, tipLength=0.3,
        )

        cv2.putText(
            frame, name.upper(),
            (round(a["x"]), max(25, round(a["y"]) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )


def make_preview(frame, visible, lines, counts, frame_number):
    annotated = frame.copy()

    for box, label in visible:
        x1, y1, x2, y2 = map(round, box)

        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), (255, 180, 30), 2
        )
        cv2.putText(
            annotated, label, (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 30), 1,
        )

    draw_lines(annotated, lines)

    height, width = annotated.shape[:2]
    scale = min(1.0, 1100 / width, 700 / height)

    display = cv2.resize(
        annotated,
        (max(1, round(width * scale)),
         max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )

    texts = [f"Frame: {frame_number}"]

    for name in ("in", "out"):
        texts.append(
            name.upper() + ": " + "  ".join(
                f"{label}={value}"
                for label, value in counts[name].items()
            )
        )

    for row, text in enumerate(texts):
        position = (10, 22 + row * 22)
        cv2.putText(
            display, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
        )
        cv2.putText(
            display, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )

    ok, encoded = cv2.imencode(
        ".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 75]
    )
    if not ok:
        raise RuntimeError("Không mã hóa được ảnh hiển thị.")

    return encoded.tobytes()


def process_video(
    config,
    base_dir,
    output_dir,
    report,
    wait_if_paused=None,
):
    video_path = Path(base_dir) / "uploads" / config["video_file"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise RuntimeError("Không mở được video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        frame_duration = 1.0 / fps
        total_value = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = (
            max(0, int(total_value))
            if math.isfinite(total_value) else 0
        )

        use_gpu = torch.cuda.is_available()
        device = 0 if use_gpu else "cpu"
        device_name = (
            torch.cuda.get_device_name(0) if use_gpu else "CPU"
        )

        report(
            message=f"Đang nạp mô hình — {device_name}",
            total=total,
            device=device_name,
        )

        model = YOLO(str(Path(base_dir) / config["model"]))
        counter = ShortTermCounter(
            config["lines"],
            max_gap=max(2, round(fps * 0.2)),
        )

        frame_number = 0
        started = None
        paused_seconds = 0.0
        last_statistics = 0.0

        with (output_dir / "events.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as event_file:
            event_writer = csv.DictWriter(
                event_file,
                fieldnames=["frame", "seconds", "line", "class"],
            )
            event_writer.writeheader()

            while True:
                if wait_if_paused is not None:
                    pause_time = wait_if_paused()

                    # Khoảng dừng trước khung đầu chưa nằm
                    # trong thời gian xử lý.
                    if started is not None:
                        paused_seconds += pause_time

                frame_started = time.perf_counter()
                ok, frame = cap.read()

                if not ok:
                    if total > 0 and frame_number < total - 2:
                        raise RuntimeError(
                            "Video bị ngắt trước khung cuối."
                        )
                    break

                if started is None:
                    started = frame_started

                height, width = frame.shape[:2]
                if (width, height) != (
                    config["width"], config["height"]
                ):
                    raise RuntimeError(
                        "Kích thước video không khớp cấu hình."
                    )

                result = model.predict(
                    source=frame,
                    classes=[2, 3, 7],
                    imgsz=config["imgsz"],
                    conf=config["conf"],
                    device=device,
                    verbose=False,
                )[0]

                boxes = result.boxes.xyxy.cpu().tolist()
                classes = result.boxes.cls.cpu().tolist()

                detections = [
                    {"box": box, "cls": int(class_id)}
                    for box, class_id in zip(boxes, classes)
                ]

                frame_number += 1
                visible, events = counter.update(
                    detections, frame_number
                )

                for event in events:
                    event_writer.writerow({
                        **event,
                        "seconds": round((frame_number - 1) / fps, 3),
                    })

                preview = make_preview(
                    frame, visible, config["lines"],
                    counter.counts, frame_number,
                )

                # Cập nhật cùng khung để tạm dừng chính xác.
                report(
                    preview=preview,
                    frame=frame_number,
                    counts=counter.counts,
                )

                now = time.perf_counter()

                if (
                    frame_number == 1
                    or events
                    or now - last_statistics >= 0.5
                ):
                    elapsed = max(
                        0.001, now - started - paused_seconds
                    )
                    report(
                        frame=frame_number,
                        total=total,
                        counts=counter.counts,
                        processing_fps=round(
                            frame_number / elapsed, 1
                        ),
                        message=(
                            f"Đang xử lý khung "
                            f"{frame_number}/{total or '?'}"
                        ),
                    )
                    last_statistics = now

                remaining = frame_duration - (
                    time.perf_counter() - frame_started
                )

                if remaining > 0:
                    time.sleep(remaining)

        if frame_number == 0:
            raise RuntimeError("Video không có khung hình đọc được.")

        with (output_dir / "counts.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as counts_file:
            writer = csv.writer(counts_file)
            writer.writerow(["Loai phuong tien", "IN", "OUT"])

            for label in CLASS_NAMES.values():
                writer.writerow([
                    label,
                    counter.counts["in"][label],
                    counter.counts["out"][label],
                ])

        elapsed = max(
            0.001,
            time.perf_counter() - started - paused_seconds,
        )

        report(
            frame=frame_number,
            total=total,
            counts=counter.counts,
            processing_fps=round(frame_number / elapsed, 1),
            message="Đã xử lý xong.",
        )

        return {
            "frame": frame_number,
            "total": total,
            "counts": counter.counts,
        }

    finally:
        cap.release()