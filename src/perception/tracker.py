"""Multi-target Tracking Framework - SORT-style tracker"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class TrackedObject:
    track_id: int
    class_name: str
    history: List[Dict] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    
    def add_detection(self, bbox, conf, frame_idx):
        self.history.append({'bbox': bbox, 'conf': conf, 'frame': frame_idx})
        self.age += 1
        self.hits += 1
    
    def get_current_bbox(self):
        if self.history:
            return self.history[-1]['bbox']
        return None
    
    def get_trajectory(self):
        return [h['bbox'] for h in self.history]


class MultiTargetTracker:
    """Maintains track associations across consecutive frames"""
    
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Initialize tracker.
        
        Args:
            max_age: Max frames to keep inactive track
            min_hits: Minimum detections before confirming track
            iou_threshold: IoU threshold for bbox association
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.tracks: List[TrackedObject] = []
        self.next_track_id = 1
        self.frame_count = 0
    
    @staticmethod
    def iou(bbox1, bbox2):
        """Calculate Intersection over Union between two bboxes"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
            return 0.0
        
        inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def match_detections(self, detections):
        """Associate new detections with existing tracks"""
        unmatched_detections = list(range(len(detections)))
        matched_pairs = []
        
        # Greedy matching based on IoU
        for track in self.tracks:
            track_bbox = track.get_current_bbox()
            if track_bbox is None:
                continue
            
            best_iou = self.iou_threshold
            best_det_idx = -1
            
            for det_idx in unmatched_detections:
                det_bbox = detections[det_idx]['bbox']
                iou = self.iou(track_bbox, det_bbox)
                
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx
            
            if best_det_idx != -1:
                matched_pairs.append((track, best_det_idx))
                unmatched_detections.remove(best_det_idx)
        
        return matched_pairs, unmatched_detections
    
    def update(self, detections):
        """Update tracks with new detections"""
        matched_pairs, unmatched_detections = self.match_detections(detections)
        
        # Update matched tracks
        for track, det_idx in matched_pairs:
            detection = detections[det_idx]
            track.add_detection(detection['bbox'], detection['conf'], self.frame_count)
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            new_track = TrackedObject(
                track_id=self.next_track_id,
                class_name=detection['class_name']
            )
            new_track.add_detection(detection['bbox'], detection['conf'], self.frame_count)
            self.tracks.append(new_track)
            self.next_track_id += 1
        
        # Remove aged-out tracks
        self.tracks = [
            t for t in self.tracks 
            if (self.frame_count - t.history[-1]['frame']) < self.max_age
        ]
        
        # Filter by minimum hits
        confirmed_tracks = [t for t in self.tracks if t.hits >= self.min_hits]
        
        self.frame_count += 1
        return confirmed_tracks
    
    def get_active_tracks(self):
        """Return all confirmed active tracks"""
        return [t for t in self.tracks if t.hits >= self.min_hits]
