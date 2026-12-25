import os

# RTSP over TCP with no buffering: lowest-latency, artifact-free frames from go2rtc / docker-wyze-bridge.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
