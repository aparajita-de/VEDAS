"""V.E.D.A.S. Demo Mode - No Model Required"""
import cv2
import numpy as np
import time
from src.perception.tracker import MultiTargetTracker
from src.navigation.odometry import VisualOdometer
from src.ui.dashboard import TacticalDashboard


def run_demo_synthetic():
    print("\n" + "="*70)
    print("V.E.D.A.S. DEMO MODE (Synthetic Data)")
    print("="*70)
    
    tracker = MultiTargetTracker(max_age=30, min_hits=3, iou_threshold=0.3)
    odometer = VisualOdometer()
    dashboard = TacticalDashboard(window_name="V.E.D.A.S. Demo")
    
    frame_width, frame_height = 640, 480
    num_frames = 200
    start_time = time.time()
    frame_count = 0
    
    try:
        for frame_idx in range(num_frames):
            # Create synthetic background
            frame = np.random.randint(0, 50, (frame_height, frame_width, 3), dtype=np.uint8)
            
            # Add some texture
            for i in range(0, frame_height, 50):
                cv2.line(frame, (0, i), (frame_width, i), (100, 100, 100), 1)
            for j in range(0, frame_width, 50):
                cv2.line(frame, (j, 0), (j, frame_height), (100, 100, 100), 1)
            
            # Generate synthetic detections (moving boxes)
            detections = []
            num_objects = 3
            
            for obj_id in range(num_objects):
                # Simple sine wave motion
                x = int(frame_width * 0.3) + int(frame_width * 0.2 * np.sin(frame_idx / 30 + obj_id))
                y = int(frame_height * 0.3) + int(frame_height * 0.2 * np.cos(frame_idx / 40 + obj_id))
                size = 40 + 20 * np.sin(frame_idx / 50 + obj_id)
                
                x1, y1 = max(0, int(x - size/2)), max(0, int(y - size/2))
                x2, y2 = min(frame_width, int(x + size/2)), min(frame_height, int(y + size/2))
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': 0.8 + 0.2 * np.sin(frame_idx / 60 + obj_id),
                    'class_id': obj_id % 3,
                    'class_name': ['Tank', 'APC', 'Artillery'][obj_id % 3]
                })
            
            # Update tracker with synthetic detections
            confirmed_tracks = tracker.update(detections)
            
            # Update odometry
            position, velocity = odometer.update_position(frame)
            
            # Visualization
            display_frame = dashboard.draw_detections(frame, detections)
            display_frame = dashboard.draw_tracks(display_frame, confirmed_tracks)
            display_frame = dashboard.draw_odometry(display_frame, position, velocity, scale=0.1)
            
            # Calculate and display FPS
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            display_frame = dashboard.draw_stats(
                display_frame, current_fps, len(detections), len(confirmed_tracks)
            )
            
            # Add frame counter
            cv2.putText(display_frame, f"Frame: {frame_idx+1}/{num_frames}",
                       (10, frame_height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            
            # Display
            key = dashboard.display_frame(display_frame, wait_ms=1)
            if key == ord('q'):
                logger.info("User requested exit")
                break
            
            frame_count += 1
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    finally:
        dashboard.close()
        
        # Statistics
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        drift = odometer.get_cumulative_drift()
        
        logger.info("\n" + "="*70)
        logger.info("DEMO COMPLETE")
        logger.info("="*70)
        logger.info(f"Total frames processed: {frame_count}")
        logger.info(f"Average FPS: {avg_fps:.2f}")
        logger.info(f"Total time: {total_time:.2f}s")
        logger.info(f"Cumulative odometry drift: {drift:.2f} pixels")
        logger.info(f"Peak tracks: {tracker.next_track_id - 1}")
        logger.info("="*70 + "\n")


def run_demo_webcam():
    """
    Run V.E.D.A.S. on webcam without detection
    Only uses odometry and tracking
    """
    
    logger.info("\n" + "="*70)
    logger.info("V.E.D.A.S. DEMO MODE (Webcam - Odometry Only)")
    logger.info("="*70)
    logger.info("This demo shows visual odometry on your webcam")
    logger.info("No detection - just positioning!\n")
    
    # Initialize components
    odometer = VisualOdometer()
    dashboard = TacticalDashboard(window_name="V.E.D.A.S. Odometry Demo")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        logger.error("Could not open webcam")
        return
    
    logger.info("Press 'q' to exit\n")
    
    start_time = time.time()
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Update odometry
            position, velocity = odometer.update_position(frame)
            
            # Visualization (odometry only)
            display_frame = dashboard.draw_odometry(frame, position, velocity, scale=0.05)
            
            # Calculate FPS
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            display_frame = dashboard.draw_stats(display_frame, current_fps, 0, 0)
            
            # Add info
            info_text = f"Visual Odometry - No Detection"
            cv2.putText(display_frame, info_text, (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            key = dashboard.display_frame(display_frame, wait_ms=1)
            if key == ord('q'):
                logger.info("User requested exit")
                break
            
            frame_count += 1
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    finally:
        cap.release()
        dashboard.close()
        
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        drift = odometer.get_cumulative_drift()
        
        logger.info("\n" + "="*70)
        logger.info("DEMO COMPLETE")
        logger.info("="*70)
        logger.info(f"Frames processed: {frame_count}")
        logger.info(f"Average FPS: {avg_fps:.2f}")
        logger.info(f"Total time: {total_time:.2f}s")
        logger.info(f"Cumulative drift: {drift:.2f} pixels")
        logger.info("="*70 + "\n")


if __name__ == "__main__":
    import sys
    
    print("\n" + "="*70)
    print("V.E.D.A.S. DEMO LAUNCHER")
    print("="*70)
    print("\nChoose a demo to run:")
    print("  1. Synthetic Data (Fast, no equipment needed)")
    print("  2. Webcam (Real-time odometry from your camera)")
    print("\nEnter choice (1 or 2): ", end="")
    
    choice = input().strip()
    
    if choice == "1":
        run_demo_synthetic()
    elif choice == "2":
        run_demo_webcam()
    else:
        print("Invalid choice!")
        sys.exit(1)
