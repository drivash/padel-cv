import cv2
import numpy as np
import json
import os
from typing import List, Tuple, Optional

class CourtHomography:
    def __init__(self, config_path: str = "data/config/homography.json"):
        """
        Calculates and manages homography transformation for a padel court.
        
        Args:
            config_path: Path to load/save the homography matrix JSON file.
        """
        self.config_path = config_path
        self.matrix: Optional[np.ndarray] = None
        
        # Real-world court logic (10m x 20m)
        self.court_width = 10.0
        self.court_length = 20.0
        
        # We expect points in this order:
        # 1. Top-Left (0, 0)
        # 2. Top-Right (10, 0)
        # 3. Bottom-Right (10, 20)
        # 4. Bottom-Left (0, 20)
        self.dst_points = np.array([
            [0, 0],
            [self.court_width, 0],
            [self.court_width, self.court_length],
            [0, self.court_length]
        ], dtype=np.float32)
        
        # Used during interactive selection
        self._interactive_points: List[Tuple[int, int]] = []
        
        if os.path.exists(self.config_path):
            self._load_matrix()

    def load_or_select(self, frame: np.ndarray):
        """Loads homography from file if it exists, otherwise requests manual selection."""
        if self.matrix is None:
            self._select_points_interactive(frame)

    def _load_matrix(self):
        """Loads the homography matrix from the JSON config file."""
        print(f"Loading homography from {self.config_path}...")
        with open(self.config_path, 'r') as f:
            data = json.load(f)
            self.matrix = np.array(data['matrix'], dtype=np.float32)

    def _save_matrix(self):
        """Saves the homography matrix to the JSON config file."""
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w') as f:
            json.dump({'matrix': self.matrix.tolist()}, f, indent=4)
        print(f"Homography saved to {self.config_path}.")

    def _mouse_callback(self, event, x, y, flags, param):
        """Callback for OpenCV window to capture mouse clicks."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self._interactive_points) < 4:
                self._interactive_points.append((x, y))
                print(f"Point {len(self._interactive_points)} selected: ({x}, {y})")

    def _select_points_interactive(self, frame: np.ndarray):
        """Opens a window for the user to select the 4 court corners."""
        print("\n--- Court Calibration ---")
        print("Please click the 4 corners of the court in the exact following order:")
        print("1. Top-Left corner")
        print("2. Top-Right corner")
        print("3. Bottom-Right corner")
        print("4. Bottom-Left corner")
        print("Press 'q' at any time to quit early (will crash if 4 points are not selected).")
        
        window_name = "Select Court Corners"
        # Reset interactive points just in case
        self._interactive_points = []
        
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        display_frame = frame.copy()
        
        while True:
            # Draw circles for selected points
            temp_frame = display_frame.copy()
            for idx, pt in enumerate(self._interactive_points):
                cv2.circle(temp_frame, pt, 5, (0, 0, 255), -1)
                cv2.putText(temp_frame, str(idx + 1), (pt[0] + 10, pt[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                
            cv2.imshow(window_name, temp_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if len(self._interactive_points) == 4:
                print("4 points collected. Calculating homography...")
                # Add a tiny delay to show the final point before closing
                cv2.imshow(window_name, temp_frame)
                cv2.waitKey(1000)
                break
            if key == ord('q'):
                print("Selection aborted by user.")
                break

        cv2.destroyAllWindows()
        
        if len(self._interactive_points) != 4:
            raise ValueError("Exactly 4 points are required to compute the homography.")
            
        src_points = np.array(self._interactive_points, dtype=np.float32)
        
        # Calculate Homography
        self.matrix, _ = cv2.findHomography(src_points, self.dst_points)
        self._save_matrix()

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        Transforms pixel coordinates to real-world meters.
        
        Args:
            points: numpy array of shape (N, 2) with (x, y) pixel coordinates.
            
        Returns:
            numpy array of shape (N, 2) with (X, Y) meter coordinates.
        """
        if self.matrix is None:
            raise ValueError("Homography matrix is not initialized. Run load_or_select(frame) first.")
            
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float32)
            
        # perspectiveTransform requires shape (N, 1, 2)
        pts_reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(pts_reshaped, self.matrix)
        
        # Return as (N, 2)
        return transformed.reshape(-1, 2)

    def is_on_court(self, real_point: Tuple[float, float], margin: float = 2.0) -> bool:
        """
        Checks if a real-world point (in meters) is within the court boundaries.
        
        Args:
            real_point: (X, Y) tuple representing coordinates in meters.
            margin: Extra distance outside the lines to be considered 'on court'.
            
        Returns:
            True if the point is inside the acceptable area, False otherwise.
        """
        x, y = real_point
        # Court bounds: X in [0, 10], Y in [0, 20]
        in_x = (-margin <= x <= self.court_width + margin)
        in_y = (-margin <= y <= self.court_length + margin)
        
        return in_x and in_y


if __name__ == "__main__":
    # Test block
    import sys
    
    sample_video = "data/samples/sample_match.mp4"
    if not os.path.exists(sample_video):
        print(f"Error: {sample_video} not found for testing.")
        sys.exit(1)
        
    cap = cv2.VideoCapture(sample_video)
    ret, test_frame = cap.read()
    cap.release()
    
    if not ret:
        print("Failed to read video frame.")
        sys.exit(1)
        
    print("Testing CourtHomography initialization...")
    homography = CourtHomography()
    homography.load_or_select(test_frame)
         
    # Test a dummy point
    dummy_pixels = np.array([[100, 100], [500, 500]])
    real_pts = homography.transform_points(dummy_pixels)
    print(f"Pixel coords:\n{dummy_pixels}")
    print(f"Real coords:\n{real_pts}")
    
    for pt in real_pts:
        is_inside = homography.is_on_court((pt[0], pt[1]))
        print(f"Point {pt} is on court? {is_inside}")
