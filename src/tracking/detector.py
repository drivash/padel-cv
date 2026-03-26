import cv2
import supervision as sv
from ultralytics import YOLO
import os

class PlayerTracker:
    def __init__(self, model_path: str = "yolov8m.pt"):
        """
        Initializes the PlayerTracker with YOLOv8 and ByteTrack.
        
        Args:
            model_path (str): Path to the YOLOv8 model weights. Defaults to yolov8m.pt.
        """
        # Load YOLO model
        self.model = YOLO(model_path)
        
        # Initialize ByteTrack for robust object tracking
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.3,  # Higher confidence to start a track (ignores noise)
            lost_track_buffer=250,           # Keep lost tracks for ~8s (for occlusions/leaving frame)
            minimum_matching_threshold=0.9,  # Allow high cost matches for fast movements (low IoU)
            minimum_consecutive_frames=3     # Require 3 consecutive frames to confirm a track
        )
        
        # Initialize annotators for drawing boxes and tracking IDs
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

    def process_video(self, source_path: str, target_path: str):
        """
        Processes a video, tracking players and saving the annotated output.
        
        Args:
            source_path (str): Path to the input video.
            target_path (str): Path where the annotated video will be saved.
        """
        print(f"Processing video: {source_path}")
        print(f"Output will be saved to: {target_path}")

        # Extract video info (resolution, fps, etc.)
        video_info = sv.VideoInfo.from_video_path(video_path=source_path)
        
        # Create a frame generator
        generator = sv.get_video_frames_generator(source_path=source_path)

        # Open video sink for saving the annotated frames
        with sv.VideoSink(target_path=target_path, video_info=video_info) as sink:
            for frame in generator:
                # 1. Run inference. We use classes=[0] to detect only persons.
                results = self.model(frame, classes=[0], verbose=False)[0]
                
                # 2. Convert to supervision Detections object
                detections = sv.Detections.from_ultralytics(results)
                
                # 3. Update the tracker with the new detections
                detections = self.tracker.update_with_detections(detections)
                
                # 4. Annotate the frame
                annotated_frame = frame.copy()
                
                # We need to ensure we only annotate if we have tracker IDs
                if len(detections) > 0 and detections.tracker_id is not None:
                    # Create labels with Tracker ID
                    labels = [
                        f"#{tracker_id}"
                        for tracker_id in detections.tracker_id
                    ]
    
                    annotated_frame = self.box_annotator.annotate(
                        scene=annotated_frame, detections=detections
                    )
                    annotated_frame = self.label_annotator.annotate(
                        scene=annotated_frame, detections=detections, labels=labels
                    )
                
                # 5. Write frame to the target video
                sink.write_frame(frame=annotated_frame)

        print("Video processing complete!")

if __name__ == "__main__":
    import argparse
    import sys
    
    # We use argparse to allow passing the video path from the command line easily
    parser = argparse.ArgumentParser(description="Run YOLOv8 object tracking on a padel video.")
    parser.add_argument("--source", type=str, help="Path to the input video")
    parser.add_argument("--target", type=str, default="outputs/result.mp4", help="Path to the output video")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="YOLOv8 model to use")
    args = parser.parse_args()

    # Determine paths
    source_video = args.source
    if not source_video:
        # Try to find a sample video
        for potential_path in ["data/samples/sample.mp4", "../../data/samples/sample.mp4"]:
            if os.path.exists(potential_path):
                source_video = potential_path
                break
                
    if not source_video or not os.path.exists(source_video):
        print("Error: Could not find a valid input video. Please provide one via --source.")
        sys.exit(1)

    target_video = args.target
    
    # Ensure outputs directory exists
    os.makedirs(os.path.dirname(target_video), exist_ok=True)
    os.makedirs(os.path.dirname(source_video), exist_ok=True) # Just in case
    
    tracker = PlayerTracker()
    tracker.process_video(source_video, target_video)
