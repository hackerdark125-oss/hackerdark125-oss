
from __future__ import annotations

import json
import cv2

from collections import defaultdict


def _box_to_payload(detection, width, height):
    x1 = int(detection.x)
    y1 = int(detection.y)
    x2 = x1 + int(detection.width)
    y2 = y1 + int(detection.height)

    return {
        "track_id": detection.track_id,
        "class": detection.class_name,
        "class_id": detection.class_id,
        "confidence": round(float(detection.confidence), 4),

        # Pixel coordinates: x1, y1, x2, y2
        "bbox_pixels": [x1, y1, x2, y2],

        # Normalized coordinates: 0-1000
        "bbox_normalized": [
            round(x1 / width * 1000),
            round(y1 / height * 1000),
            round(x2 / width * 1000),
            round(y2 / height * 1000),
        ],
    }


def build_tracking_context(results, frame_position, history_window=5):
    """Build current detections and recent ByteTrack trajectories."""

    if not results:
        raise ValueError("No tracking results available")

    if not 0 <= frame_position < len(results):
        raise ValueError("Invalid sampled-frame position")

    current = results[frame_position]
    height, width = current.annotated_frame.shape[:2]

    detections = [
        _box_to_payload(item, width, height)
        for item in current.detections
    ]

    # Build recent history using ByteTrack IDs.
    track_history = defaultdict(list)

    start = max(0, frame_position - history_window + 1)

    for result in results[start:frame_position + 1]:
        for item in result.detections:
            if item.track_id is None:
                continue

            track_history[item.track_id].append({
                "frame_index": result.frame_index,
                "timestamp_seconds": result.timestamp_seconds,
                "class": item.class_name,
                "bbox_pixels": [
                    item.x,
                    item.y,
                    item.x + item.width,
                    item.y + item.height,
                ],
            })

    current_ids = {
        item.track_id
        for item in current.detections
        if item.track_id is not None
    }

    history = {
        str(track_id): track_history[track_id]
        for track_id in current_ids
    }

    return {
        "frame_index": current.frame_index,
        "timestamp_seconds": current.timestamp_seconds,
        "image_width": width,
        "image_height": height,
        "detections": detections,
        "track_history": history,
    }


def explain_frame_with_gemini(
    frame_bgr,
    tracking_context,
    api_key,
    model="gemini-2.5-flash",
):
    """Send a frame and its YOLO/ByteTrack context to Gemini."""

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    # Import lazily so existing non-Gemini workflows still work.
    from google import genai
    from google.genai import types

    success, encoded = cv2.imencode(".jpg", frame_bgr)

    if not success:
        raise ValueError("Could not encode frame")

    client = genai.Client(api_key=api_key)

    image_part = types.Part.from_bytes(
        data=encoded.tobytes(),
        mime_type="image/jpeg",
    )

    prompt = f"""
You are the visual explanation component of BLINDSPOT 2.0.

You are given:
1. An image frame.
2. YOLO object detections.
3. ByteTrack tracking IDs and recent box history.

Use the supplied detection data as the authoritative detector output.

Explain:
- What is visibly happening in the frame.
- Which detected objects are present.
- Where they are located in the image.
- Whether tracked objects appear to have moved in recent samples.
- Any important uncertainty or ambiguity.

Rules:
- Do not invent objects or tracking IDs.
- A track ID is a temporary identifier, not a person's identity.
- Do not claim an object's intention or future movement.
- Distinguish detector observations from your own visual interpretation.
- If evidence is insufficient, explicitly say so.

Tracking context:
{json.dumps(tracking_context, ensure_ascii=False)}
"""

    response = client.models.generate_content(
        model=model,
        contents=[image_part, prompt],
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=600,
        ),
    )

    return response.text or "Gemini returned no explanation."
    
