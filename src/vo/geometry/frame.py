#!/usr/bin/env python3
import numpy as np
from threading import Lock

class Frame:
    """
    Frame class representing a frame in the SLAM system for Bundle Adjustment.
    Contains pose, inlier map points, and their corresponding 2D features.
    """
    
    def __init__(self, frame_id, timestamp, pose, keypoints, descriptors, camera_matrix):
        """
        Initialize a frame.
        
        Args:
            frame_id: Unique ID for this frame
            timestamp: Timestamp of the frame
            pose: 4x4 pose matrix (camera to world transformation)
            keypoints: List of OpenCV keypoints
            descriptors: ORB descriptors for the keypoints
            camera_matrix: 3x3 camera intrinsic matrix
        """
        self.frame_id = frame_id
        self.timestamp = timestamp
        self.pose = pose.copy()  # 4x4 pose matrix
        self.keypoints = list(keypoints) if keypoints is not None else []
        self.descriptors = descriptors.copy() if descriptors is not None else None
        self.camera_matrix = camera_matrix.copy()
        
        # 3D-2D correspondences: {feature_id: (point_3d, keypoint)}
        # These are the triangulated 3D points and their corresponding 2D keypoints
        self.point_3d_correspondences = {}
        
        # Inlier map point associations: {feature_id: map_point}
        # These are the map points that survived pose recovery inliers
        self.inlier_map_points = {}
        
        # Thread safety
        self.lock = Lock()
    
    def add_3d_2d_correspondence(self, feature_id, point_3d, keypoint):
        """
        Add a 3D-2D correspondence for a feature.
        
        Args:
            feature_id: Index of the feature in this frame
            point_3d: 3D point in world coordinates
            keypoint: Corresponding 2D keypoint
        """
        with self.lock:
            self.point_3d_correspondences[feature_id] = (point_3d, keypoint)
    
    def has_3d_2d_correspondence(self, feature_id):
        """
        Check if a feature already has a 3D-2D correspondence.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            True if feature has 3D-2D correspondence, False otherwise
        """
        with self.lock:
            return feature_id in self.point_3d_correspondences
    
    def get_3d_2d_correspondence(self, feature_id):
        """
        Get the 3D-2D correspondence for a feature.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            Tuple of (point_3d, keypoint) if exists, None otherwise
        """
        with self.lock:
            return self.point_3d_correspondences.get(feature_id, None)
    
    def get_all_3d_2d_correspondences(self):
        """
        Get all 3D-2D correspondences.
        
        Returns:
            Dictionary of {feature_id: (point_3d, keypoint)}
        """
        with self.lock:
            return self.point_3d_correspondences.copy()
    
    def get_3d_points(self):
        """
        Get all 3D points from correspondences.
        
        Returns:
            List of 3D points
        """
        with self.lock:
            return [point_3d for point_3d, _ in self.point_3d_correspondences.values()]
    
    def get_correspondence_count(self):
        """
        Get the number of 3D-2D correspondences.
        
        Returns:
            Number of correspondences
        """
        with self.lock:
            return len(self.point_3d_correspondences)
    
    def add_inlier_map_point(self, feature_id, map_point):
        """
        Associate an inlier map point with a feature in this frame.
        
        Args:
            feature_id: Index of the feature in this frame
            map_point: MapPoint object
        """
        with self.lock:
            self.inlier_map_points[feature_id] = map_point
    
    def remove_inlier_map_point(self, feature_id):
        """
        Remove an inlier map point association.
        
        Args:
            feature_id: Index of the feature
        """
        with self.lock:
            if feature_id in self.inlier_map_points:
                del self.inlier_map_points[feature_id]
    
    def get_inlier_map_point(self, feature_id):
        """
        Get the inlier map point associated with a feature.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            MapPoint object if associated, None otherwise
        """
        with self.lock:
            return self.inlier_map_points.get(feature_id, None)
    
    def get_inlier_map_points(self):
        """
        Get all inlier map point associations.
        
        Returns:
            Dictionary of {feature_id: map_point}
        """
        with self.lock:
            return self.inlier_map_points.copy()
    
    def has_inlier_map_point(self, feature_id):
        """
        Check if a feature has an associated inlier map point.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            True if feature has associated inlier map point, False otherwise
        """
        with self.lock:
            return feature_id in self.inlier_map_points
    
    def get_pose(self):
        """
        Get the pose of this frame.
        
        Returns:
            4x4 pose matrix
        """
        with self.lock:
            return self.pose.copy()
    
    def set_pose(self, pose):
        """
        Set the pose of this frame.
        
        Args:
            pose: New 4x4 pose matrix
        """
        with self.lock:
            self.pose = pose.copy()
    
    def get_camera_center(self):
        """
        Get the camera center in world coordinates.
        
        Returns:
            3D camera center position
        """
        with self.lock:
            return self.pose[:3, 3].copy()
    
    def get_rotation(self):
        """
        Get the rotation matrix of this frame.
        
        Returns:
            3x3 rotation matrix
        """
        with self.lock:
            return self.pose[:3, :3].copy()
    
    def get_translation(self):
        """
        Get the translation vector of this frame.
        
        Returns:
            3D translation vector
        """
        with self.lock:
            return self.pose[:3, 3].copy()
    
    def get_keypoint(self, feature_id):
        """
        Get a keypoint by feature ID.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            OpenCV keypoint if valid, None otherwise
        """
        with self.lock:
            if 0 <= feature_id < len(self.keypoints):
                return self.keypoints[feature_id]
            return None
    
    def get_keypoints(self):
        """
        Get all keypoints.
        
        Returns:
            List of OpenCV keypoints
        """
        with self.lock:
            return self.keypoints.copy()
    
    def get_descriptor(self, feature_id):
        """
        Get a descriptor by feature ID.
        
        Args:
            feature_id: Index of the feature
            
        Returns:
            ORB descriptor if valid, None otherwise
        """
        with self.lock:
            if self.descriptors is not None and 0 <= feature_id < len(self.descriptors):
                return self.descriptors[feature_id]
            return None
    
    def get_descriptors(self):
        """
        Get all descriptors.
        
        Returns:
            ORB descriptors array
        """
        with self.lock:
            return self.descriptors.copy() if self.descriptors is not None else None
    
    def project_point(self, point_3d):
        """
        Project a 3D point to 2D image coordinates.
        
        Args:
            point_3d: 3D point in world coordinates
            
        Returns:
            2D image coordinates (u, v) if valid, None otherwise
        """
        with self.lock:
            # Transform point to camera coordinates
            point_cam = np.linalg.inv(self.pose) @ np.append(point_3d, 1.0)
            point_cam = point_cam[:3] / point_cam[3]
            
            # Check if point is in front of camera
            if point_cam[2] <= 0:
                return None
            
            # Project to image coordinates
            point_2d = self.camera_matrix @ point_cam
            point_2d = point_2d[:2] / point_2d[2]
            
            return point_2d
    
    def get_inlier_count(self):
        """
        Get the number of inlier map points in this frame.
        
        Returns:
            Number of inlier map points
        """
        with self.lock:
            return len(self.inlier_map_points)
    
    def get_inlier_observations(self):
        """
        Get all inlier observations as (feature_id, map_point, keypoint) tuples.
        
        Returns:
            List of (feature_id, map_point, keypoint) tuples
        """
        with self.lock:
            observations = []
            for feature_id, map_point in self.inlier_map_points.items():
                if 0 <= feature_id < len(self.keypoints):
                    keypoint = self.keypoints[feature_id]
                    observations.append((feature_id, map_point, keypoint))
            return observations
    
    def is_in_frustum(self, point_3d, margin=1.0):
        """
        Check if a 3D point is in the viewing frustum of this frame.
        
        Args:
            point_3d: 3D point in world coordinates
            margin: Margin around the image boundaries
            
        Returns:
            True if in frustum, False otherwise
        """
        with self.lock:
            # Project point to image coordinates
            point_2d = self.project_point(point_3d)
            if point_2d is None:
                return False
            
            u, v = point_2d
            height, width = 480, 640  # Assuming standard image size
            
            # Check if point is within image boundaries with margin
            if u < -margin or u > width + margin or v < -margin or v > height + margin:
                return False
            
            # Check if point is in front of camera (already done in project_point)
            return True 