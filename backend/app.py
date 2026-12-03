
import os
import uuid
import threading
import traceback
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from process_video import process_video


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"

UPLOAD_FOLDER = BACKEND_DIR / "uploads"
RESULT_FOLDER = BACKEND_DIR / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


# =========================================================
# FLASK CONFIGURATION
# =========================================================

app = Flask(__name__)

CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


# =========================================================
# JOB MANAGEMENT
# =========================================================

jobs = {}

jobs_lock = threading.Lock()

active_job_id = None


# =========================================================
# SERVE WEBSITE
# =========================================================

@app.route("/")
def home():

    return send_from_directory(
        str(FRONTEND_DIR),
        "index.html"
    )


@app.route("/<path:filename>")
def frontend_files(filename):

    return send_from_directory(
        str(FRONTEND_DIR),
        filename
    )


# =========================================================
# BACKEND HEALTH CHECK
# =========================================================

@app.route("/api/health")
def health():

    return jsonify({
        "success": True,
        "message": "Badminton Footwork Detection backend is running."
    })


# =========================================================
# BACKGROUND VIDEO PROCESSING
# =========================================================

def process_video_background(job_id, input_path, output_path):

    global active_job_id

    try:

        with jobs_lock:

            jobs[job_id]["status"] = "processing"
            jobs[job_id]["message"] = "Analyzing video..."

        print("\n========================================")
        print("VIDEO PROCESSING STARTED")
        print("Job ID:", job_id)
        print("Input:", input_path)
        print("========================================")

        success, player_performance = process_video(
            str(input_path),
            str(output_path)
        )

        if not success:
            raise RuntimeError(
                "Video processing failed. Check terminal."
            )

        if not output_path.exists():
            raise FileNotFoundError(
                "Processed video was not created."
            )

        if output_path.stat().st_size == 0:
            raise RuntimeError(
                "Processed video is empty."
            )

        video_url = "/results/" + output_path.name

        with jobs_lock:

            jobs[job_id].update({
                "status": "completed",
                "message": "Video processed successfully.",
                "video_url": video_url,
                "output_video": video_url,
                "player_performance": player_performance
            })

        print("\nVIDEO PROCESSING COMPLETED")
        print("Output:", output_path)

    except Exception as error:

        print("\nVIDEO PROCESSING ERROR:")
        traceback.print_exc()

        with jobs_lock:

            if job_id in jobs:

                jobs[job_id].update({
                    "status": "failed",
                    "message": str(error)
                })

    finally:

        # Delete uploaded input video.

        if input_path.exists():

            try:

                os.remove(input_path)
                print("Uploaded video deleted.")

            except OSError as error:

                print("Upload cleanup error:", error)

        # Release processing slot.

        with jobs_lock:

            if active_job_id == job_id:
                active_job_id = None

        print("Processing job finished:", job_id)


# =========================================================
# UPLOAD VIDEO
# =========================================================

@app.route("/upload", methods=["POST"])
def upload_video():

    global active_job_id

    if "video" not in request.files:

        return jsonify({
            "success": False,
            "message": "No video received."
        }), 400

    video = request.files["video"]

    if not video.filename:

        return jsonify({
            "success": False,
            "message": "Please select a video."
        }), 400

    filename = secure_filename(video.filename)

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        return jsonify({
            "success": False,
            "message": "Unsupported video format."
        }), 400

    job_id = uuid.uuid4().hex[:12]

    input_path = UPLOAD_FOLDER / (
        f"upload_{job_id}{extension}"
    )

    output_path = RESULT_FOLDER / (
        f"processed_{job_id}.mp4"
    )

    # Reserve processing slot.

    with jobs_lock:

        if active_job_id is not None:

            return jsonify({
                "success": False,
                "message": "Another video is processing. Please wait."
            }), 409

        active_job_id = job_id

        jobs[job_id] = {
            "status": "uploading",
            "message": "Uploading video..."
        }

    try:

        video.save(str(input_path))

        with jobs_lock:

            jobs[job_id].update({
                "status": "queued",
                "message": "Video uploaded. Processing will start."
            })

        worker = threading.Thread(
            target=process_video_background,
            args=(
                job_id,
                input_path,
                output_path
            ),
            daemon=True
        )

        worker.start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Video uploaded successfully."
        }), 202

    except Exception as error:

        print("\nUPLOAD ERROR:")
        traceback.print_exc()

        if input_path.exists():

            try:
                os.remove(input_path)
            except OSError:
                pass

        with jobs_lock:

            jobs[job_id] = {
                "status": "failed",
                "message": str(error)
            }

            if active_job_id == job_id:
                active_job_id = None

        return jsonify({
            "success": False,
            "message": str(error)
        }), 500


# =========================================================
# CHECK VIDEO PROCESSING STATUS
# =========================================================

@app.route("/status/<job_id>", methods=["GET"])
def check_status(job_id):

    with jobs_lock:

        if job_id not in jobs:

            return jsonify({
                "success": False,
                "status": "not_found",
                "message": "Processing job not found."
            }), 404

        result = jobs[job_id].copy()

    result["success"] = (
        result["status"] == "completed"
    )

    return jsonify(result), 200


# =========================================================
# SERVE PROCESSED VIDEOS
# =========================================================

@app.route("/results/<path:filename>")
def serve_result(filename):

    return send_from_directory(
        str(RESULT_FOLDER),
        filename
    )


# =========================================================
# ERROR HANDLERS
# =========================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "message": "Video file is too large."
    }), 413


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("BADMINTON FOOTWORK DETECTION")
    print("========================================")
    print("Website: http://127.0.0.1:5000")
    print("Backend ready.")
    print("========================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )
