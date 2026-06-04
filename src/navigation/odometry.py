"""GPS-Denied Visual Navigation Framework"""
import cv2
import numpy as np


class VisualOdometer:
    def __init__(self, lk_window_size=21, max_pyramid_level=3, max_corners=150):
        self.lk_params = dict(
            winSize=(lk_window_size, lk_window_size),
            maxLevel=max_pyramid_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        self.max_corners = max_corners
        self.prev_gray = None
        self.prev_pts = None
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])
        
        # Position history for drift analysis
        self.position_history = [self.position.copy()]
    
    def update_position(self, frame):
        """
        Process new frame and update position estimate.
        
        Args:
            frame: Input BGR frame from camera
            
        Returns:
            position: Current (x, y) position in pixel coordinates
            velocity: Median displacement vector (dx, dy)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        velocity_vector = np.array([0.0, 0.0])
        
        # Initialize on first frame
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(
                gray, 
                maxCorners=self.max_corners,
                qualityLevel=0.01,
                minDistance=15
            )
            return self.position.copy(), velocity_vector
        
        # Track feature points across frames
        if self.prev_pts is not None and len(self.prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_pts, None, **self.lk_params
            )
            
            # Filter valid tracks (status == 1)
            good_old = self.prev_pts[status == 1]
            good_new = next_pts[status == 1]
            
            if len(good_new) > 5:
                # Calculate median displacement (robust to outliers)
                displacements = good_new - good_old
                median_dx = np.median(displacements[:, 0])
                median_dy = np.median(displacements[:, 1])
                
                velocity_vector = np.array([median_dx, median_dy])
                self.velocity = velocity_vector
                self.position += velocity_vector
                self.position_history.append(self.position.copy())
                
                logger.debug(f"[VEDAS] Position: {self.position}, Velocity: {velocity_vector}")
            
            # Replenish feature points if tracking coverage is low
            if len(good_new) < 50:
                self.prev_pts = cv2.goodFeaturesToTrack(
                    gray,
                    maxCorners=self.max_corners,
                    qualityLevel=0.01,
                    minDistance=15
                )
            else:
                self.prev_pts = good_new.reshape(-1, 1, 2)
        
        self.prev_gray = gray.copy()
        return self.position.copy(), velocity_vector
    
    def get_cumulative_drift(self):
        """
        Calculate cumulative positional drift over tracking duration.
        Useful for performance analysis in continuous flight tests.
        
        Returns:
            Total drift magnitude in pixels
        """
        if len(self.position_history) > 1:
            total_distance = 0.0
            for i in range(1, len(self.position_history)):
                delta = self.position_history[i] - self.position_history[i-1]
                total_distance += np.linalg.norm(delta)
            return total_distance
        return 0.0
    
    def reset(self):
        """Reset odometer to origin"""
        self.prev_gray = None
        self.prev_pts = None
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])
        self.position_history = [self.position.copy()]
        logger.info("[VEDAS] Visual odometer reset to origin")
