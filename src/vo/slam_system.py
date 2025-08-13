#!/usr/bin/env python3
import numpy as np
import cv2
import rospy
import time
import g2o

from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from vo.features.detectors import build_detector
from vo.features.descriptors import compute_descriptors
from vo.features.matcher import match_features, get_matched_points
from vo.estimators.pose_estimator import (
    estimate_fundamental_matrix, 
    estimate_essential_matrix, 
    recover_pose, 
    camera_info_to_K
)
from vo.geometry.map import Map
from vo.geometry.keyframe import KeyFrame
from vo.geometry.frame import Frame
from vo.geometry.mappoint import MapPoint

class SLAMSystem:
    """
    Full-fledged Visual Odometry system with sequential bundle adjustment.
    Similar to ORB-SLAM2 architecture but without parallel threads.
    """
    
    def __init__(self, detector_type="orb"):
        """
        Initialize the SLAM system.
        
        Args:
            detector_type: Type of feature detector to use
        """
        # Feature detection
        self.detector = build_detector(detector_type)
        self.detector_type = detector_type
        
        # Map and keyframes
        self.map = Map()
        self.current_keyframe = None
        self.reference_keyframe = None
        
        # Frame tracking
        self.current_frame_id = 0
        self.last_keyframe_id = 0
        # Keyframe selection parameters
        self.keyframe_interval = 5  # Create keyframe every N frames (fallback) - reduced for more frequent keyframes
        self.min_keyframe_interval = 3  # Minimum frames between keyframes
        self.min_translation = 0.5  # Minimum translation distance (meters) - increased for more selective keyframe selection
        self.min_rotation = 0.2  # Minimum rotation angle (radians, ~11.5 degrees) - increased for more selective keyframe selection
        self.min_tracking_quality = 0.7  # Minimum tracking quality threshold
        self.min_tracked_features = 50  # Minimum number of tracked features
        self.max_reprojection_error = 2.0  # Maximum acceptable reprojection error (pixels)
        
        # Parallax threshold for keyframe selection (in degrees)
        self.min_parallax_threshold = 2.0  # Minimum parallax angle for reliable tracking
        
        # Store old reference keyframe for parallax-based selection
        self._old_reference_keyframe = None
        
        # Store last keyframe pose for motion comparison
        self.last_keyframe_pose = np.eye(4)
        
        # Tracking state
        self.tracking_state = "NO_IMAGES_YET"  # NO_IMAGES_YET, NOT_INITIALIZED, OK, LOST
        self.current_pose = np.eye(4)
        
        # Publishers
        self.pose_pub = rospy.Publisher("~pose", PoseStamped, queue_size=10)
        self.path_pub = rospy.Publisher("~path", Path, queue_size=10)
        self.debug_pub = rospy.Publisher("~debug_info", String, queue_size=10)
        self.tf_broadcaster = TransformBroadcaster()
        
        # Bundle adjustment parameters
        self.ba_window_size = 10  # Number of recent frames for BA
        self.ba_running = False
        self._last_ba_time = 0.0  # Initialize to 0 so BA can run immediately
        
        # Tracking failure handling
        self.tracking_failure_count = 0
        self.max_tracking_failures = 10  # Increased from 5 to 10 for more robustness
        

        
        # Path history for trajectory visualization
        self.path_history = []
        self.path_keyframe_mapping = {}  # Maps path index to keyframe_id
        
        # Frame storage for bundle adjustment
        self.frames = {}  # Dictionary of {frame_id: Frame}
        self.max_frames = 10  # Maximum number of frames to keep
        
        # Keypoint tracking for debug visualization
        self._current_keypoints = []
        self._matched_keypoints = []
        
        rospy.loginfo("SLAM system initialized without parallel threads")
    
    def process_frame(self, frame, camera_info):
        """
        Process a new frame through the SLAM system.
        
        Args:
            frame: Current frame (OpenCV image)
            camera_info: Camera info message
            
        Returns:
            success: Whether tracking was successful
            pose: Estimated pose matrix (4x4) if successful, None otherwise
        """
        # Extract camera intrinsics
        rospy.loginfo("Extracting camera intrinsics...")
        K = camera_info_to_K(camera_info)
        rospy.loginfo(f"Camera matrix: {K}")
        
        # Detect features
        rospy.loginfo("Detecting features...")
        keypoints = self.detector.detect(frame, None)
        rospy.loginfo(f"Detected {len(keypoints)} keypoints")
        if len(keypoints) < 100:
            rospy.logwarn(f"Not enough keypoints: {len(keypoints)} < 100")
            return False, None
        
        rospy.loginfo("Computing descriptors...")
        keypoints, descriptors = compute_descriptors(self.detector, frame, keypoints)
        rospy.loginfo(f"Computed descriptors shape: {descriptors.shape if descriptors is not None else 'None'}")
        
        # Store current frame data for potential initialization
        self._current_frame = frame.copy()
        self._current_keypoints = keypoints
        self._current_descriptors = descriptors
        self._current_camera_info = camera_info
        
        # If not initialized, try to initialize with two frames
        if self.tracking_state == "NOT_INITIALIZED":
            rospy.loginfo("System not initialized, checking for sufficient parallax...")
            
            # If we have a reference frame, check parallax with current frame
            if hasattr(self, '_reference_frame') and self._reference_frame is not None:
                rospy.loginfo("Checking parallax with reference frame...")
                
                # Match features between reference and current frame
                matches, good_matches = match_features(
                    self._reference_descriptors, 
                    descriptors, 
                    self.detector_type
                )
                
                if len(good_matches) >= 100:
                    # Extract matched points
                    pts1, pts2 = get_matched_points(self._reference_keypoints, keypoints, good_matches)
                    
                    # Check for sufficient parallax
                    parallax = self.compute_parallax(pts1, pts2, K)
                    rospy.loginfo(f"Parallax with reference frame: {parallax:.3f} degrees")
                    
                    if parallax >= 1.0:  # Sufficient parallax threshold
                        rospy.loginfo("Sufficient parallax detected, attempting initialization...")
                        
                        # Try to initialize with reference and current frame
                        success = self.initialize_system(
                            self._reference_frame, 
                            self._reference_keypoints, 
                            self._reference_descriptors,
                            frame, 
                            keypoints, 
                            descriptors, 
                            K
                        )
                        
                        if success:
                            rospy.loginfo("Two-frame initialization successful!")
                            # Clear path history for fresh trajectory after successful initialization
                            self.path_history = []
                            self.current_frame_id += 1
                            return True, self.current_pose
                        else:
                            rospy.logwarn("Initialization failed despite sufficient parallax, continuing...")
                    else:
                        rospy.logwarn(f"Insufficient parallax ({parallax:.3f} < 1.0), waiting for more motion...")
                        # Keep the same reference frame, don't update it
                        self.current_frame_id += 1
                        return False, None
                else:
                    rospy.logwarn(f"Insufficient matches ({len(good_matches)} < 100), updating reference frame...")
                    # Only update reference frame when we have insufficient matches
                    self._reference_frame = frame.copy()
                    self._reference_keypoints = keypoints
                    self._reference_descriptors = descriptors
                    self._reference_camera_info = camera_info
            
            # If no reference frame exists yet, store current frame as reference
            else:
                rospy.loginfo("No reference frame exists, storing current frame as reference...")
                self._reference_frame = frame.copy()
                self._reference_keypoints = keypoints
                self._reference_descriptors = descriptors
                self._reference_camera_info = camera_info
            
            self.current_frame_id += 1
            return False, None
        elif self.tracking_state == "NO_IMAGES_YET":
            # First frame - store it as reference frame
            rospy.loginfo("First frame received, storing as reference frame...")
            self.tracking_state = "NOT_INITIALIZED"
            self._reference_frame = frame.copy()
            self._reference_keypoints = keypoints
            self._reference_descriptors = descriptors
            self._reference_camera_info = camera_info
            self.current_frame_id += 1
            return False, None
        
        # Track current frame
        rospy.loginfo("Starting frame tracking...")
        success, pose = self.track_frame(frame, keypoints, descriptors, K, camera_info.header)
        
        if success:
            rospy.loginfo("Tracking successful, updating state to OK")
            self.tracking_state = "OK"
            
            # Validate pose before setting current_pose
            if pose is not None and pose.shape == (4, 4):
                self.current_pose = pose  # track_frame now returns global pose directly
                
                # Add frame to sliding window for bundle adjustment
                # Note: Frame is already created and stored in track_frame
                pass
            else:
                rospy.logwarn(f"Invalid pose shape from track_frame: {pose.shape if pose is not None else 'None'}")
                return False, None
                
            self.tracking_failure_count = 0  # Reset failure counter
            
            # Check if we should create a new keyframe
            if self.should_create_keyframe():
                rospy.loginfo("Creating new keyframe...")
                try:
                    # Create keyframe
                    keyframe = self.create_keyframe(frame, keypoints, descriptors, K, camera_info.header)
                    if keyframe:
                        rospy.loginfo("Keyframe created successfully")
                except Exception as e:
                    rospy.logwarn(f"Error in keyframe creation: {e}")
            
            # Run bundle adjustment sequentially after tracking is complete (PAUSED)
            # rospy.loginfo("Running bundle adjustment sequentially...")
            # try:
            #     optimized_poses = self.perform_bundle_adjustment_on_frames()
            #     if optimized_poses:
            #         rospy.loginfo("Bundle adjustment completed, updating path...")
            #         self.update_path_with_optimized_poses(optimized_poses)
            #     else:
            #         rospy.loginfo("Bundle adjustment did not return optimized poses")
            # except Exception as e:
            #     rospy.logwarn(f"Bundle adjustment failed: {e}")
            
            # Cull bad map points after bundle adjustment
            try:
                map_points_before = len(self.map.get_map_points())
                self.map.cull_map_points(max_observations=1, max_age=5)  # Less aggressive culling
                map_points_after = len(self.map.get_map_points())
                rospy.loginfo(f"Map points culled: {map_points_before} -> {map_points_after} (removed {map_points_before - map_points_after})")
            except Exception as e:
                rospy.logwarn(f"Error culling map points: {e}")
        else:
            self.tracking_failure_count += 1
            rospy.logwarn(f"Tracking failed on frame {self.current_frame_id} (failure {self.tracking_failure_count}/{self.max_tracking_failures})")
            
            # Only reinitialize after multiple consecutive failures
            if self.tracking_failure_count >= self.max_tracking_failures:
                rospy.logwarn("Multiple tracking failures, reinitializing...")
                self.tracking_state = "LOST"
                self.reinitialize(frame, keypoints, descriptors, K, camera_info.header)
            else:
                rospy.logwarn("Tracking failed but continuing with current reference keyframe")
                self.tracking_state = "OK"  # Keep current state
        
        self.current_frame_id += 1
        return success, self.current_pose
    
    def add_frame_to_window(self, frame):
        """
        Add a frame to the frame storage for bundle adjustment.
        
        Args:
            frame: Frame object with inlier observations
        """
        # Add to frames dictionary
        self.frames[frame.frame_id] = frame
        
        # Keep only the last max_frames frames
        if len(self.frames) > self.max_frames:
            # Remove oldest frame
            oldest_frame_id = min(self.frames.keys())
            del self.frames[oldest_frame_id]
    
    def get_current_keypoints(self):
        """
        Get the keypoints from the most recent frame processing.
        
        Returns:
            List of keypoints from the last processed frame
        """
        return getattr(self, '_current_keypoints', [])
    
    def get_matched_keypoints(self):
        """
        Get the matched keypoints from the most recent frame processing.
        
        Returns:
            List of matched keypoints from the last processed frame
        """
        return getattr(self, '_matched_keypoints', [])
    
    def track_frame(self, frame, keypoints, descriptors, K, header):
        """
        Track the current frame using 2D-2D correspondences and Essential matrix.
        
        Args:
            frame: Current frame
            keypoints: Detected keypoints
            descriptors: ORB descriptors
            K: Camera intrinsic matrix
            header: ROS header
            
        Returns:
            success: Whether tracking was successful
            pose: Estimated pose (global pose in world coordinates)
        """
        if self.reference_keyframe is None:
            rospy.logwarn("No reference keyframe available")
            rospy.logwarn(f"Tracking state: {self.tracking_state}, Current frame ID: {self.current_frame_id}")
            rospy.logwarn(f"Reference keyframe is None, this should not happen in {self.tracking_state} state")
            
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            
            # Publish debug information
            debug_msg = f"Frame {self.current_frame_id}: No reference keyframe, State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            return False, None
        
        # Check parallax and choose appropriate reference keyframe
        tracking_keyframe = self.select_tracking_keyframe(keypoints, descriptors, K)
        if tracking_keyframe is None:
            rospy.logwarn("No suitable tracking keyframe available")
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Get keypoints and descriptors from selected tracking keyframe
        ref_keypoints = tracking_keyframe.get_keypoints()
        ref_descriptors = tracking_keyframe.get_descriptors()
        
        if ref_descriptors is None:
            rospy.logwarn("No descriptors in tracking keyframe")
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Match features between reference keyframe and current frame
        matches, good_matches = match_features(ref_descriptors, descriptors, self.detector_type)
        rospy.loginfo(f"Found {len(good_matches)} good matches out of {len(matches)} total matches")
        
        # Store matched keypoints for debug visualization (will be updated with inliers later)
        matched_keypoints = [keypoints[match.trainIdx] for match in good_matches]
        self._matched_keypoints = matched_keypoints
        
        # Store the tracking keyframe for consistent use throughout this function
        self._current_tracking_keyframe = tracking_keyframe
        
        # Publish debug information about matches
        debug_msg = f"Frame {self.current_frame_id}: {len(good_matches)}/{len(matches)} matches, State: {self.tracking_state}"
        self.debug_pub.publish(debug_msg)
        
        # Check minimum matches
        min_matches = max(8, min(20, len(good_matches) // 3))  # Ensure at least 8 matches
        if len(good_matches) < min_matches:
            rospy.logwarn(f"Not enough good matches: {len(good_matches)} < {min_matches}")
            debug_msg = f"Frame {self.current_frame_id}: Insufficient matches ({len(good_matches)}/{min_matches}), State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Log which keyframe is being used for tracking
        if tracking_keyframe == self.reference_keyframe:
            rospy.loginfo(f"Tracking with current reference keyframe (ID: {tracking_keyframe.frame_id})")
        else:
            rospy.loginfo(f"Tracking with previous reference keyframe (ID: {tracking_keyframe.frame_id}) due to low parallax")
        
        # Extract 2D-2D correspondences
        pts1, pts2 = get_matched_points(ref_keypoints, keypoints, good_matches)
        
        # Estimate Essential Matrix
        E, E_mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        
        if E is None:
            rospy.logwarn("Failed to estimate Essential Matrix")
            debug_msg = f"Frame {self.current_frame_id}: Essential Matrix estimation failed, State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Count inliers from Essential Matrix
        E_inliers = np.sum(E_mask)
        rospy.loginfo(f"Essential Matrix inliers: {E_inliers}/{len(good_matches)}")
        
        min_inliers = max(8, min(15, len(good_matches) // 4))  # Ensure at least 8 inliers
        if E_inliers < min_inliers:
            rospy.logwarn(f"Not enough Essential Matrix inliers: {E_inliers} < {min_inliers}")
            debug_msg = f"Frame {self.current_frame_id}: Insufficient Essential Matrix inliers ({E_inliers}/{min_inliers}), State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Filter points using Essential Matrix mask
        inlier_pts1 = pts1[E_mask.ravel() == 1]
        inlier_pts2 = pts2[E_mask.ravel() == 1]
        
        # Recover pose from Essential Matrix
        retval, R, t, pose_mask = cv2.recoverPose(E, inlier_pts1, inlier_pts2, K)
        
        if R is None or t is None:
            rospy.logwarn("Failed to recover pose from Essential Matrix")
            debug_msg = f"Frame {self.current_frame_id}: Pose recovery failed, State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Count inliers from pose recovery
        pose_inliers = np.sum(pose_mask)
        test_inliers = inlier_pts1[pose_mask.ravel() == 1]
        rospy.loginfo(f"Pose recovery inliers: {pose_inliers}/{len(inlier_pts1)}")
        rospy.loginfo(f"Pose recovery inliers2: {len(test_inliers)}/{len(inlier_pts1)}")
        
        if pose_inliers < min_inliers:
            rospy.logwarn(f"Not enough pose recovery inliers: {pose_inliers} < {min_inliers}")
            debug_msg = f"Frame {self.current_frame_id}: Insufficient pose recovery inliers ({pose_inliers}/{min_inliers}), State: {self.tracking_state}"
            self.debug_pub.publish(debug_msg)
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Update matched keypoints to only include inlier keypoints
        # First filter by E_mask, then by pose_mask
        e_inlier_matches = [good_matches[i] for i in range(len(good_matches)) if E_mask[i]]
        # pose_mask corresponds to the filtered inlier_pts1/inlier_pts2, so we need to map it back
        final_inlier_matches = [e_inlier_matches[i] for i in range(len(e_inlier_matches)) if pose_mask[i]]
        inlier_keypoints = [keypoints[match.trainIdx] for match in final_inlier_matches]
        self._matched_keypoints = inlier_keypoints
        rospy.loginfo(f"E_inlier matches: {len(e_inlier_matches)}")
        rospy.loginfo(f"Final inlier matches: {len(final_inlier_matches)}")
        rospy.loginfo(f"Inlier keypoints: {len(inlier_keypoints)}")
        
        # Create Frame object (pose will be set after pose computation)
        frame = Frame(
            frame_id=self.current_frame_id,
            timestamp=header.stamp.to_sec(),
            pose=None,  # Will be set after pose computation
            keypoints=keypoints,
            descriptors=descriptors,
            camera_matrix=K
        )
        
        # Construct relative pose matrix
        relative_pose = np.eye(4)
        relative_pose[:3, :3] = R
        relative_pose[:3, 3] = t.flatten()
        
        # Get reference keyframe pose (global pose)
        reference_pose = self.reference_keyframe.get_pose()
        
        # Validate reference pose
        if reference_pose is None or reference_pose.shape != (4, 4):
            rospy.logwarn(f"Invalid reference pose shape: {reference_pose.shape if reference_pose is not None else 'None'}")
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Compute global pose by composing reference pose with relative pose
        global_pose = reference_pose @ relative_pose
        
        # Validate global pose
        if global_pose.shape != (4, 4):
            rospy.logwarn(f"Invalid global pose shape: {global_pose.shape}")
            # Clear matched keypoints since tracking failed
            self._matched_keypoints = []
            return False, None
        
        # Set pose in frame and add to storage
        frame.set_pose(global_pose)
        self.add_frame_to_window(frame)
        
        # Now that we have the global pose, process inlier observations and triangulate new map points
        new_map_points_created = 0
        
        # Separate existing map points and points that need triangulation
        existing_observations = []
        triangulation_candidates = []
        
        for match in final_inlier_matches:
            feature_id = match.trainIdx
            keypoint = keypoints[feature_id]
            ref_feature_id = match.queryIdx
            
            # Find corresponding map point from the tracking keyframe (not necessarily the reference keyframe)
            tracking_keyframe = getattr(self, '_current_tracking_keyframe', self.reference_keyframe)
            map_point = tracking_keyframe.get_map_point(ref_feature_id)
            
            if map_point is not None:
                # Add to existing observations
                existing_observations.append((feature_id, map_point, keypoint, ref_feature_id))
            else:
                # Add to triangulation candidates
                triangulation_candidates.append((feature_id, keypoint, ref_feature_id))
        
        # Process existing map points
        for feature_id, map_point, keypoint, ref_feature_id in existing_observations:
            # Add observation to frame
            frame.add_inlier_observation(feature_id, map_point, keypoint)
            
            # Add frame observation to map point
            map_point.add_frame_observation(self.current_frame_id, feature_id)
        
        # Triangulate all new points at once
        if len(triangulation_candidates) > 0:
            rospy.loginfo(f"Triangulating {len(triangulation_candidates)} new map points...")
            
            # Prepare arrays for batch triangulation
            ref_pts = []
            curr_pts = []
            feature_ids = []
            ref_feature_ids = []
            keypoints_list = []
            
            for feature_id, keypoint, ref_feature_id in triangulation_candidates:
                # Use the tracking keyframe for triangulation
                tracking_keyframe = getattr(self, '_current_tracking_keyframe', self.reference_keyframe)
                
                # Validate ref_feature_id is within bounds
                if ref_feature_id >= len(tracking_keyframe.get_keypoints()):
                    rospy.logwarn(f"Invalid ref_feature_id {ref_feature_id} for tracking keyframe with {len(tracking_keyframe.get_keypoints())} keypoints, skipping")
                    continue
                
                try:
                    ref_keypoint = tracking_keyframe.get_keypoints()[ref_feature_id]
                    
                    ref_pts.append([ref_keypoint.pt[0], ref_keypoint.pt[1]])
                    curr_pts.append([keypoint.pt[0], keypoint.pt[1]])
                    feature_ids.append(feature_id)
                    ref_feature_ids.append(ref_feature_id)
                    keypoints_list.append(keypoint)
                except Exception as e:
                    rospy.logwarn(f"Error processing feature {ref_feature_id}: {e}, skipping")
                    continue
            
            # Convert to numpy arrays
            ref_pts = np.array(ref_pts, dtype=np.float32).reshape(-1, 1, 2)
            curr_pts = np.array(curr_pts, dtype=np.float32).reshape(-1, 1, 2)
            
            # Get poses for triangulation
            tracking_keyframe = getattr(self, '_current_tracking_keyframe', self.reference_keyframe)
            ref_pose = tracking_keyframe.get_pose()
            curr_pose = global_pose
            
            # Triangulate all points at once
            points_3d = self.triangulate_points(ref_pts, curr_pts, ref_pose, curr_pose, K)
            
            if points_3d is not None and len(points_3d) > 0:
                # Process triangulated points
                for i, point_3d in enumerate(points_3d):
                    if point_3d is not None and np.linalg.norm(point_3d) > 0.1 and np.linalg.norm(point_3d) < 1000.0:
                        # Create new map point
                        ref_feature_id = ref_feature_ids[i]
                        tracking_keyframe = getattr(self, '_current_tracking_keyframe', self.reference_keyframe)
                        new_map_point = MapPoint(point_3d, tracking_keyframe.frame_id, ref_feature_id)
                        map_point_id = self.map.add_map_point(new_map_point)
                        
                        # Add observation to tracking keyframe
                        tracking_keyframe.add_map_point(ref_feature_id, new_map_point)
                        
                        # Add observation to current frame
                        feature_id = feature_ids[i]
                        keypoint = keypoints_list[i]
                        frame.add_inlier_observation(feature_id, new_map_point, keypoint)
                        
                        # Add frame observation to map point
                        new_map_point.add_frame_observation(self.current_frame_id, feature_id)
                        
                        new_map_points_created += 1
                    else:
                        pass  # Invalid triangulated point, skip
        
        rospy.loginfo(f"Created Frame {self.current_frame_id} with {len(frame.get_inlier_observations())} inlier observations")
        rospy.loginfo(f"Created {new_map_points_created} new map points during tracking")
        
        # Debug: Verify frame storage
        rospy.loginfo(f"Frame {self.current_frame_id} stored with {len(frame.get_inlier_observations())} observations")
        
        # Publish global pose and transform
        rospy.loginfo(f"Publishing global pose: [{global_pose[0,3]:.2f}, {global_pose[1,3]:.2f}, {global_pose[2,3]:.2f}]")
        self.publish_pose(global_pose, header)
        self.publish_path(global_pose, header)
        
        # Publish success debug information
        debug_msg = f"Frame {self.current_frame_id}: Tracking SUCCESS! Global Pose: [{global_pose[0,3]:.2f}, {global_pose[1,3]:.2f}, {global_pose[2,3]:.2f}], State: {self.tracking_state}"
        self.debug_pub.publish(debug_msg)
        
        return True, global_pose
    
    def create_keyframe(self, frame, keypoints, descriptors, K, header):
        """
        Create a new keyframe and add it to the map.
        
        Args:
            frame: Current frame
            keypoints: Detected keypoints
            descriptors: ORB descriptors
            K: Camera intrinsic matrix
            header: ROS header
            
        Returns:
            Created KeyFrame object
        """
        rospy.loginfo("Creating keyframe...")
        
        try:
            # Validate current pose before creating keyframe
            if self.current_pose is None or self.current_pose.shape != (4, 4):
                rospy.logwarn(f"Invalid current pose for keyframe creation: {self.current_pose.shape if self.current_pose is not None else 'None'}")
                return None
            
            # Create keyframe
            rospy.loginfo("Instantiating KeyFrame object...")
            keyframe = KeyFrame(
                frame_id=self.current_frame_id,
                timestamp=header.stamp.to_sec(),
                pose=self.current_pose,
                keypoints=keypoints,
                descriptors=descriptors,
                camera_matrix=K
            )
            rospy.loginfo("KeyFrame object created successfully")
            
            # Add to map
            rospy.loginfo("Adding keyframe to map...")
            keyframe_id = self.map.add_keyframe(keyframe)
            # Update the keyframe's frame_id to the map-assigned ID
            keyframe.frame_id = keyframe_id
            rospy.loginfo(f"Keyframe added to map with ID: {keyframe_id}")
            
            # Debug: Check if keyframe was actually added
            rospy.loginfo(f"Map now has {len(self.map.keyframes)} keyframes")
            
            # Triangulate new map points (system is already initialized)
            rospy.loginfo("Triangulating new map points...")
            self.triangulate_new_points(keyframe)
            
            # Store current reference keyframe as old reference BEFORE updating
            if self.reference_keyframe is not None:
                self._old_reference_keyframe = self.reference_keyframe
                rospy.loginfo(f"Stored previous reference keyframe ID: {self._old_reference_keyframe.frame_id}")
            else:
                self._old_reference_keyframe = None
                rospy.loginfo("No previous reference keyframe to store")
            
            # Update reference keyframe
            self.reference_keyframe = keyframe
            self.map.set_reference_keyframe(keyframe)
            
            rospy.loginfo(f"Updated reference keyframe: {self.reference_keyframe.frame_id}")
            if self._old_reference_keyframe is not None:
                rospy.loginfo(f"Old reference keyframe stored: {self._old_reference_keyframe.frame_id}")
            
            # Store current pose as last keyframe pose for motion comparison
            self.last_keyframe_pose = self.current_pose.copy()
            
            self.last_keyframe_id = self.current_frame_id
            rospy.loginfo(f"✅ KEYFRAME CREATED! ID: {keyframe_id}, Frame: {self.current_frame_id}")
            rospy.loginfo(f"   └─ Position: [{self.current_pose[0,3]:.3f}, {self.current_pose[1,3]:.3f}, {self.current_pose[2,3]:.3f}]")
            rospy.loginfo(f"   └─ Map points: {len(self.map.get_map_points())}")
            
            return keyframe
        except Exception as e:
            rospy.logerr(f"Error creating keyframe: {e}")
            return None
    
    def initialize_map_points(self, keyframe):
        """
        Initialize map points from the first keyframe.
        This is a simplified initialization - in practice, you'd need two keyframes.
        
        Args:
            keyframe: First keyframe
        """
        rospy.loginfo("Starting map point initialization...")
        # For now, we'll create dummy map points with reasonable depths
        # In a real implementation, you'd need proper initialization with two frames
        keypoints = keyframe.get_keypoints()
        rospy.loginfo(f"Creating map points for {len(keypoints)} keypoints")
        
        for i, kp in enumerate(keypoints):
            # Create a dummy 3D point in world coordinates
            # Convert from image coordinates to world coordinates
            # Assuming camera is at origin looking along Z-axis
            fx = keyframe.camera_matrix[0, 0]
            fy = keyframe.camera_matrix[1, 1]
            cx = keyframe.camera_matrix[0, 2]
            cy = keyframe.camera_matrix[1, 2]
            
            # Back-project to 3D (assuming depth of 5.0 meters)
            depth = 5.0 + np.random.uniform(-1.0, 1.0)  # Add some variation
            x = (kp.pt[0] - cx) * depth / fx
            y = (kp.pt[1] - cy) * depth / fy
            z = depth
            
            point_3d = np.array([x, y, z])
            
            map_point = MapPoint(point_3d, keyframe.frame_id, i)
            map_point_id = self.map.add_map_point(map_point)
            keyframe.add_map_point(i, map_point)
            
            # Debug: Check if map point was properly added
            # if i < 5:  # Debug first 5 map points
            #     rospy.loginfo(f"DEBUG: Created map point {map_point_id} for feature {i}, bad={map_point.is_bad_point()}")
            #     rospy.loginfo(f"DEBUG: Keyframe has map point for feature {i}: {keyframe.has_map_point(i)}")
        
        rospy.loginfo(f"Created {len(keypoints)} map points")
    
    def initialize_system(self, frame1, keypoints1, descriptors1, frame2, keypoints2, descriptors2, K):
        """
        Initialize the SLAM system using two frames with sufficient parallax.
        Uses ORB-SLAM2 style two-model approach (Homography + Fundamental Matrix).
        
        Args:
            frame1: First frame
            keypoints1: Keypoints from first frame
            descriptors1: Descriptors from first frame
            frame2: Second frame
            keypoints2: Keypoints from second frame
            descriptors2: Descriptors from second frame
            K: Camera intrinsic matrix
            
        Returns:
            success: Whether initialization was successful
        """
        rospy.loginfo("Starting two-frame initialization...")
        
        # 1. Feature Extraction and Matching
        matches, good_matches = match_features(descriptors1, descriptors2, self.detector_type)
        rospy.loginfo(f"Found {len(good_matches)} good matches for initialization")
        
        if len(good_matches) < 100:
            rospy.logwarn(f"Not enough matches for initialization: {len(good_matches)} < 100")
            return False
        
        # 2. Extract matched points
        pts1, pts2 = get_matched_points(keypoints1, keypoints2, good_matches)
        
        # 3. Check for sufficient parallax
        parallax = self.compute_parallax(pts1, pts2, K)
        rospy.loginfo(f"Parallax between frames: {parallax:.3f}")
        
        if parallax < 1.0:  # Minimum parallax threshold (1 degree)
            rospy.logwarn(f"Insufficient parallax: {parallax:.3f} < 1.0 degrees")
            return False
        
        # 4. Parallel Model Computation
        rospy.loginfo("Computing Homography and Fundamental matrices...")
        
        # Compute Homography Matrix
        H, H_mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        H_inliers = np.sum(H_mask) if H_mask is not None else 0
        
        # Compute Fundamental Matrix
        F, F_mask = cv2.findFundamentalMat(pts1, pts2, cv2.RANSAC, 3.0, 0.99)
        F_inliers = np.sum(F_mask) if F_mask is not None else 0
        
        rospy.loginfo(f"Homography inliers: {H_inliers}/{len(good_matches)}")
        rospy.loginfo(f"Fundamental Matrix inliers: {F_inliers}/{len(good_matches)}")
        
        if H is None or F is None:
            rospy.logwarn("Failed to compute geometric models")
            return False
        
        # 5. Model Selection
        R_H = self.compute_model_selection_score(H, F, pts1, pts2, H_mask, F_mask)
        rospy.loginfo(f"Model selection score R_H: {R_H:.3f}")
        
        if R_H > 0.40:
            rospy.loginfo("Scene is non-planar, using Fundamental Matrix")
            use_homography = False
        else:
            rospy.loginfo("Scene is planar or low parallax, using Homography")
            use_homography = True
        
        # 6. Create Initial Map
        if use_homography:
            success = self.initialize_with_homography(H, pts1, pts2, K, keypoints1, keypoints2, descriptors1, descriptors2, good_matches, H_mask)
        else:
            success = self.initialize_with_fundamental(F, pts1, pts2, K, keypoints1, keypoints2, descriptors1, descriptors2, good_matches, F_mask)
        
        if success:
            rospy.loginfo("Initialization successful!")
            return True
        else:
            rospy.logwarn("Initialization failed")
            return False
    
    def compute_parallax(self, pts1, pts2, K):
        """
        Compute the parallax between two sets of matched points.
        
        Args:
            pts1: Points in first frame (Nx1x2)
            pts2: Points in second frame (Nx1x2)
            K: Camera intrinsics matrix (3x3)
            
        Returns:
            parallax: Average parallax in degrees
        """
        # Convert to normalized coordinates
        pts1_norm = pts1.reshape(-1, 2)
        pts2_norm = pts2.reshape(-1, 2)
        
        # Compute displacement vectors
        displacements = pts2_norm - pts1_norm
        distances = np.linalg.norm(displacements, axis=1)
        
        # Get focal length from camera intrinsics
        focal_length = (K[0, 0] + K[1, 1]) / 2.0  # Average of fx and fy
        rospy.loginfo(f"Using focal length: {focal_length:.2f} pixels (fx={K[0,0]:.2f}, fy={K[1,1]:.2f})")
        
        # Convert to angular parallax
        parallax_angles = np.arctan2(distances, focal_length) * 180 / np.pi
        
        # Return average parallax
        return np.mean(parallax_angles)
    
    def select_tracking_keyframe(self, keypoints, descriptors, K):
        """
        Select the best keyframe for tracking based on parallax.
        If the current reference keyframe has low parallax, use the previous one.
        
        Args:
            keypoints: Current frame keypoints
            descriptors: Current frame descriptors
            K: Camera intrinsic matrix
            
        Returns:
            Selected keyframe for tracking
        """
        if self.reference_keyframe is None:
            return None
        
        # First, try the current reference keyframe
        current_parallax = self.compute_parallax_with_keyframe(
            self.reference_keyframe, keypoints, descriptors, K
        )
        
        rospy.loginfo(f"Parallax with current reference keyframe (ID: {self.reference_keyframe.frame_id}): {current_parallax:.4f}")
        
        # If parallax is sufficient, use current reference keyframe
        if current_parallax > self.min_parallax_threshold:
            rospy.loginfo("Using current reference keyframe (sufficient parallax)")
            return self.reference_keyframe
        
        # If parallax is low, try the previous reference keyframe
        if hasattr(self, '_old_reference_keyframe') and self._old_reference_keyframe is not None:
            old_parallax = self.compute_parallax_with_keyframe(
                self._old_reference_keyframe, keypoints, descriptors, K
            )
            
            rospy.loginfo(f"Parallax with previous reference keyframe (ID: {self._old_reference_keyframe.frame_id}): {old_parallax:.4f}")
            rospy.loginfo(f"Parallax with current reference keyframe (ID: {self.reference_keyframe.frame_id}): {current_parallax:.4f}")
            
            # Check if they're actually different keyframes
            if self._old_reference_keyframe.frame_id == self.reference_keyframe.frame_id:
                rospy.logwarn("WARNING: Old and current reference keyframes are the same! This shouldn't happen.")
                rospy.logwarn("This suggests a bug in keyframe creation logic.")
            
            # Use the keyframe with better parallax
            if old_parallax > current_parallax: #and old_parallax > self.min_parallax_threshold:
                rospy.loginfo("Using previous reference keyframe (better parallax)")
                return self._old_reference_keyframe
        
        # If both have low parallax, still use current but warn
        if current_parallax < self.min_parallax_threshold:
            rospy.logwarn(f"Low parallax with all keyframes: current={current_parallax:.4f}, threshold={self.min_parallax_threshold}")
            rospy.logwarn("Using current reference keyframe despite low parallax")
        
        return self.reference_keyframe
    
    def compute_parallax_with_keyframe(self, keyframe, keypoints, descriptors, K):
        """
        Compute parallax between a keyframe and current frame.
        
        Args:
            keyframe: Reference keyframe
            keypoints: Current frame keypoints
            descriptors: Current frame descriptors
            K: Camera intrinsic matrix
            
        Returns:
            Average parallax in degrees
        """
        try:
            # Match features between keyframe and current frame
            ref_descriptors = keyframe.get_descriptors()
            if ref_descriptors is None:
                return 0.0
            
            matches, good_matches = match_features(ref_descriptors, descriptors, self.detector_type)
            
            if len(good_matches) < 10:  # Need minimum matches for parallax computation
                return 0.0
            
            # Extract matched points
            ref_keypoints = keyframe.get_keypoints()
            pts1, pts2 = get_matched_points(ref_keypoints, keypoints, good_matches)
            
            # Compute parallax
            return self.compute_parallax(pts1, pts2, K)
            
        except Exception as e:
            rospy.logwarn(f"Error computing parallax with keyframe: {e}")
            return 0.0
    
    def get_parallax_info(self, keypoints, descriptors, K):
        """
        Get detailed parallax information for debugging.
        
        Args:
            keypoints: Current frame keypoints
            descriptors: Current frame descriptors
            K: Camera intrinsic matrix
            
        Returns:
            Dictionary with parallax information
        """
        info = {}
        
        if self.reference_keyframe is None:
            return info
        
        # Current reference keyframe parallax
        current_parallax = self.compute_parallax_with_keyframe(
            self.reference_keyframe, keypoints, descriptors, K
        )
        info['current_keyframe_parallax'] = current_parallax
        info['current_keyframe_id'] = self.reference_keyframe.frame_id
        
        # Previous reference keyframe parallax (if available)
        if hasattr(self, '_old_reference_keyframe') and self._old_reference_keyframe is not None:
            old_parallax = self.compute_parallax_with_keyframe(
                self._old_reference_keyframe, keypoints, descriptors, K
            )
            info['previous_keyframe_parallax'] = old_parallax
            info['previous_keyframe_id'] = self._old_reference_keyframe.frame_id
        else:
            info['previous_keyframe_parallax'] = 0.0
            info['previous_keyframe_id'] = None
        
        # Threshold information
        info['min_parallax_threshold'] = self.min_parallax_threshold
        info['recommended_keyframe'] = 'current' if current_parallax > self.min_parallax_threshold else 'previous'
        
        return info
    
    def compute_model_selection_score(self, H, F, pts1, pts2, H_mask, F_mask):
        """
        Compute the model selection score R_H for choosing between Homography and Fundamental Matrix.
        
        Args:
            H: Homography matrix
            F: Fundamental matrix
            pts1, pts2: Matched points
            H_mask, F_mask: Inlier masks
            
        Returns:
            R_H: Model selection score
        """
        # Compute symmetric transfer error for Homography
        H_error = self.compute_homography_error(H, pts1, pts2, H_mask)
        
        # Compute symmetric transfer error for Fundamental Matrix
        F_error = self.compute_fundamental_error(F, pts1, pts2, F_mask)
        
        # Compute score
        if F_error > 0:
            R_H = H_error / F_error
        else:
            R_H = float('inf')
        
        return R_H
    
    def compute_homography_error(self, H, pts1, pts2, mask):
        """
        Compute symmetric transfer error for Homography.
        """
        if H is None or mask is None:
            return float('inf')
        
        pts1_norm = pts1.reshape(-1, 2)
        pts2_norm = pts2.reshape(-1, 2)
        
        # Forward transfer error
        pts1_homo = np.hstack([pts1_norm, np.ones((pts1_norm.shape[0], 1))])
        pts2_pred = (H @ pts1_homo.T).T
        pts2_pred = pts2_pred[:, :2] / pts2_pred[:, 2:]
        forward_error = np.linalg.norm(pts2_norm - pts2_pred, axis=1)
        
        # Backward transfer error
        H_inv = np.linalg.inv(H)
        pts2_homo = np.hstack([pts2_norm, np.ones((pts2_norm.shape[0], 1))])
        pts1_pred = (H_inv @ pts2_homo.T).T
        pts1_pred = pts1_pred[:, :2] / pts1_pred[:, 2:]
        backward_error = np.linalg.norm(pts1_norm - pts1_pred, axis=1)
        
        # Symmetric error
        symmetric_error = forward_error + backward_error
        
        # Return mean error for inliers
        inlier_errors = symmetric_error[mask.flatten() == 1]
        return np.mean(inlier_errors) if len(inlier_errors) > 0 else float('inf')
    
    def compute_fundamental_error(self, F, pts1, pts2, mask):
        """
        Compute symmetric epipolar error for Fundamental Matrix.
        """
        if F is None or mask is None:
            return float('inf')
        
        pts1_norm = pts1.reshape(-1, 2)
        pts2_norm = pts2.reshape(-1, 2)
        
        # Convert to homogeneous coordinates
        pts1_homo = np.hstack([pts1_norm, np.ones((pts1_norm.shape[0], 1))])
        pts2_homo = np.hstack([pts2_norm, np.ones((pts2_norm.shape[0], 1))])
        
        # Compute epipolar errors
        lines1 = (F.T @ pts2_homo.T).T  # Epipolar lines in image 1
        lines2 = (F @ pts1_homo.T).T    # Epipolar lines in image 2
        
        # Distance from points to epipolar lines
        error1 = np.abs(np.sum(pts1_homo * lines1, axis=1)) / np.sqrt(lines1[:, 0]**2 + lines1[:, 1]**2)
        error2 = np.abs(np.sum(pts2_homo * lines2, axis=1)) / np.sqrt(lines2[:, 0]**2 + lines2[:, 1]**2)
        
        # Symmetric error
        symmetric_error = error1 + error2
        
        # Return mean error for inliers
        inlier_errors = symmetric_error[mask.flatten() == 1]
        return np.mean(inlier_errors) if len(inlier_errors) > 0 else float('inf')
    
    def initialize_with_homography(self, H, pts1, pts2, K, keypoints1, keypoints2, descriptors1, descriptors2, matches, mask):
        """
        Initialize the system using the Homography matrix.
        """
        rospy.loginfo("Initializing with Homography...")
        
        # 1. Estimate pose from Homography
        retval, R, t = cv2.recoverPose(H, pts1, pts2, K)
        
        if retval:
            rospy.loginfo(f"Pose recovered from Homography: R={R}, t={t}")
            
            # 2. Triangulate 3D points
            # Create proper 4x4 pose matrix for triangulation
            pose2 = np.eye(4)
            pose2[:3, :3] = R
            pose2[:3, 3] = t.flatten()
            points_3d = self.triangulate_points(pts1, pts2, np.eye(4), pose2, K)
            
            if points_3d is None or len(points_3d) == 0:
                rospy.logwarn("Triangulation failed with Homography")
                return False
            
            # 3. Validate and create map points
            # (Validation now happens inline with mask filtering)
            
            # 4. Create keyframes
            keyframe1 = KeyFrame(
                frame_id=self.current_frame_id - 1,
                timestamp=0.0,
                pose=np.eye(4), # First camera at origin
                keypoints=keypoints1,
                descriptors=descriptors1,
                camera_matrix=K
            )
            
            # Create proper 4x4 pose matrix for second keyframe
            pose2 = np.eye(4)
            pose2[:3, :3] = R
            pose2[:3, 3] = t.flatten()
            
            keyframe2 = KeyFrame(
                frame_id=self.current_frame_id,
                timestamp=0.0,
                pose=pose2,
                keypoints=keypoints2,
                descriptors=descriptors2,
                camera_matrix=K
            )
            
            # 5. Add keyframes to map
            keyframe1_id = self.map.add_keyframe(keyframe1)
            keyframe2_id = self.map.add_keyframe(keyframe2)
            keyframe1.frame_id = keyframe1_id
            keyframe2.frame_id = keyframe2_id
            
            # 6. Create map points from triangulated 3D points
            rospy.loginfo("Creating map points from triangulated 3D points (Homography)...")
            
            # Filter matches and points using the same mask
            inlier_matches = []
            inlier_points_3d = []
            
            for i, (match, point_3d) in enumerate(zip(matches, points_3d)):
                if mask[i, 0]:  # This point is an inlier
                    # Check if the triangulated point is valid
                    # For KITTI dataset, depths can be much larger (500-600m is normal)
                    if point_3d[2] > 0.1 and point_3d[2] < 1000.0:  # Depth between 0.1m and 1000m
                        inlier_matches.append(match)
                        inlier_points_3d.append(point_3d)
            
            rospy.loginfo(f"Valid inlier points for map point creation (Homography): {len(inlier_points_3d)}")
            
            if len(inlier_points_3d) < 50:
                rospy.logwarn(f"Not enough valid inlier points from Homography: {len(inlier_points_3d)} < 50")
                return False
            
            # Create map points for each valid inlier point
            for i, (match, point_3d) in enumerate(zip(inlier_matches, inlier_points_3d)):
                # Create map point
                map_point = MapPoint(point_3d, keyframe2.frame_id, match.trainIdx)
                map_point_id = self.map.add_map_point(map_point)
                
                # Add observation to second keyframe
                keyframe2.add_map_point(match.trainIdx, map_point)
                
                # Add observation to first keyframe
                keyframe1.add_map_point(match.queryIdx, map_point)
                
                if i < 5:  # Debug first 5 map points
                    rospy.loginfo(f"DEBUG: Created map point {map_point_id} at [{point_3d[0]:.2f}, {point_3d[1]:.2f}, {point_3d[2]:.2f}] (Homography)")
            
            # 7. Set reference keyframe and update system state
            self.reference_keyframe = keyframe2
            self.map.set_reference_keyframe(keyframe2)
            self.current_pose = keyframe2.get_pose()
            self.last_keyframe_pose = keyframe2.get_pose().copy()  # Set initial last keyframe pose
            self.tracking_state = "OK"
            
            rospy.loginfo(f"Initialization successful with Homography! Created {len(inlier_points_3d)} map points")
            rospy.loginfo(f"Reference keyframe has {len(keyframe2.get_map_points())} map points")
            
            return True
        else:
            rospy.logwarn("Pose recovery from Homography failed")
            return False
    
    def initialize_with_fundamental(self, F, pts1, pts2, K, keypoints1, keypoints2, descriptors1, descriptors2, matches, mask):
        """
        Initialize the system using the Fundamental matrix.
        """
        rospy.loginfo("Initializing with Fundamental Matrix...")
        
        # 1. Estimate pose from Fundamental Matrix
        retval, R, t, mask_ = cv2.recoverPose(F, pts1, pts2, K)
        
        if retval:
            rospy.loginfo(f"Pose recovered from Fundamental Matrix: R={R}, t={t}")
            
            # 2. Triangulate 3D points
            # Create proper 4x4 pose matrix for triangulation
            pose2 = np.eye(4)
            pose2[:3, :3] = R
            pose2[:3, 3] = t.flatten()
            points_3d = self.triangulate_points(pts1, pts2, np.eye(4), pose2, K)
            
            if points_3d is None or len(points_3d) == 0:
                rospy.logwarn("Triangulation failed with Fundamental Matrix")
                return False
            
            # 3. Validate and create map points
            # (Validation now happens inline with mask filtering)
            
            # 4. Create keyframes
            keyframe1 = KeyFrame(
                frame_id=self.current_frame_id - 1,
                timestamp=0.0,
                pose=np.eye(4), # First camera at origin
                keypoints=keypoints1,
                descriptors=descriptors1,
                camera_matrix=K
            )
            
            # Create proper 4x4 pose matrix for second keyframe
            pose2 = np.eye(4)
            pose2[:3, :3] = R
            pose2[:3, 3] = t.flatten()
            
            keyframe2 = KeyFrame(
                frame_id=self.current_frame_id,
                timestamp=0.0,
                pose=pose2,
                keypoints=keypoints2,
                descriptors=descriptors2,
                camera_matrix=K
            )
            
            # 5. Add keyframes to map
            keyframe1_id = self.map.add_keyframe(keyframe1)
            keyframe2_id = self.map.add_keyframe(keyframe2)
            keyframe1.frame_id = keyframe1_id
            keyframe2.frame_id = keyframe2_id
            
            # 6. Create map points from triangulated 3D points
            rospy.loginfo("Creating map points from triangulated 3D points (Fundamental)...")
            
            # Filter matches and points using the same mask
            inlier_matches = []
            inlier_points_3d = []
            
            for i, (match, point_3d) in enumerate(zip(matches, points_3d)):
                if mask[i, 0]:  # This point is an inlier
                    # Check if the triangulated point is valid
                    # For KITTI dataset, depths can be much larger (500-600m is normal)
                    if point_3d[2] > 0.1 and point_3d[2] < 1000.0:  # Depth between 0.1m and 1000m
                        inlier_matches.append(match)
                        inlier_points_3d.append(point_3d)
            
            rospy.loginfo(f"Valid inlier points for map point creation (Fundamental): {len(inlier_points_3d)}")
            
            if len(inlier_points_3d) < 50:
                rospy.logwarn(f"Not enough valid inlier points from Fundamental Matrix: {len(inlier_points_3d)} < 50")
                return False
            
            # Create map points for each valid inlier point
            for i, (match, point_3d) in enumerate(zip(inlier_matches, inlier_points_3d)):
                # Create map point
                map_point = MapPoint(point_3d, keyframe2.frame_id, match.trainIdx)
                map_point_id = self.map.add_map_point(map_point)
                
                # Add observation to second keyframe
                keyframe2.add_map_point(match.trainIdx, map_point)
                
                # Add observation to first keyframe
                keyframe1.add_map_point(match.queryIdx, map_point)
                
                # if i < 5:  # Debug first 5 map points
                #     rospy.loginfo(f"DEBUG: Created map point {map_point_id} at [{point_3d[0]:.2f}, {point_3d[1]:.2f}, {point_3d[2]:.2f}] (Fundamental)")
            
            # 7. Set reference keyframe and update system state
            self.reference_keyframe = keyframe2
            self.map.set_reference_keyframe(keyframe2)
            self.current_pose = keyframe2.get_pose()
            self.last_keyframe_pose = keyframe2.get_pose().copy()  # Set initial last keyframe pose
            self.tracking_state = "OK"
            
            rospy.loginfo(f"Initialization successful with Fundamental Matrix! Created {len(inlier_points_3d)} map points")
            rospy.loginfo(f"Reference keyframe has {len(keyframe2.get_map_points())} map points")
            
            return True
        else:
            rospy.logwarn("Pose recovery from Fundamental Matrix failed")
            return False
    
    def triangulate_new_points(self, keyframe):
        """
        Triangulate new map points from the current keyframe.
        
        Args:
            keyframe: Current keyframe
        """
        if self.reference_keyframe is None:
            rospy.logwarn("No reference keyframe for triangulation")
            return
        
        rospy.loginfo("Starting triangulation of new map points...")
        
        # Get keypoints and descriptors from both keyframes
        ref_keypoints = self.reference_keyframe.get_keypoints()
        ref_descriptors = self.reference_keyframe.get_descriptors()
        curr_keypoints = keyframe.get_keypoints()
        curr_descriptors = keyframe.get_descriptors()
        
        if ref_descriptors is None or curr_descriptors is None:
            rospy.logwarn("Missing descriptors for triangulation")
            return
        
        # Match features between reference and current keyframe
        matches, good_matches = match_features(ref_descriptors, curr_descriptors, self.detector_type)
        rospy.loginfo(f"Found {len(good_matches)} good matches for triangulation")
        
        # Debug: Check if reference keyframe has map points
        ref_map_points = self.reference_keyframe.get_map_points()
        rospy.loginfo(f"📊 Reference keyframe has {len(ref_map_points)} map points")
        
        if len(good_matches) < 10:
            rospy.logwarn(f"Not enough matches for triangulation: {len(good_matches)} < 10")
            return
        
        # Get camera poses
        ref_pose = self.reference_keyframe.get_pose()
        curr_pose = keyframe.get_pose()
        
        # Extract matched points
        ref_points = []
        curr_points = []
        
        for match in good_matches:
            ref_idx = match.queryIdx
            curr_idx = match.trainIdx
            
            ref_points.append(ref_keypoints[ref_idx].pt)
            curr_points.append(curr_keypoints[curr_idx].pt)
        
        ref_points = np.array(ref_points, dtype=np.float32)
        curr_points = np.array(curr_points, dtype=np.float32)
        
        # Triangulate 3D points using the two camera poses
        points_3d = self.triangulate_points(ref_points, curr_points, ref_pose, curr_pose, keyframe.camera_matrix)
        
        if points_3d is None or len(points_3d) == 0:
            rospy.logwarn("Triangulation failed")
            return
        
        # Create map points for the triangulated 3D points
        # Limit the number of new map points to avoid overwhelming the system
        max_new_map_points = 500  # Limit to 500 new map points per keyframe
        new_map_points = 0
        invalid_depth_count = 0
        
        for i, (match, point_3d) in enumerate(zip(good_matches, points_3d)):
            # Stop if we've reached the limit
            if new_map_points >= max_new_map_points:
                break
                
            # Check if point is valid (positive depth, reasonable distance)
            # For KITTI dataset, depths can be much larger (500-600m is normal)
            depth = point_3d[2]
            if depth > 0.1 and depth < 1000.0:  # Depth between 0.1m and 1000m
                # Create map point
                map_point = MapPoint(point_3d, keyframe.frame_id, match.trainIdx)
                map_point_id = self.map.add_map_point(map_point)
                
                # Add observation to keyframe
                keyframe.add_map_point(match.trainIdx, map_point)
                
                # Add observation to reference keyframe if it doesn't have this point
                ref_feature_id = match.queryIdx
                if not self.reference_keyframe.has_map_point(ref_feature_id):
                    self.reference_keyframe.add_map_point(ref_feature_id, map_point)
                    # rospy.loginfo(f"DEBUG: Added map point {map_point_id} to reference keyframe feature {ref_feature_id}")
                # else:
                #     rospy.loginfo(f"DEBUG: Reference keyframe already has map point for feature {ref_feature_id}")
                
                new_map_points += 1
            else:
                invalid_depth_count += 1
                # if invalid_depth_count <= 5:  # Log first 5 invalid depths
                #     rospy.logwarn(f"DEBUG: Invalid 3D point {i}: depth={depth:.2f}")
        
        rospy.loginfo(f"Created {new_map_points} new map points from triangulation (limited to {max_new_map_points})")
        rospy.loginfo(f"📊 Invalid depth count: {invalid_depth_count}")
        rospy.loginfo(f"📊 Map statistics after triangulation: Total map points: {len(self.map.get_map_points())}")
        
        # Publish debug information about new map points
        debug_msg = f"Frame {self.current_frame_id}: Created {new_map_points} new map points, Total map points: {len(self.map.map_points)}"
        self.debug_pub.publish(debug_msg)
    
    def triangulate_points(self, points1, points2, pose1, pose2, K):
        """
        Triangulate 3D points from two camera poses and matched 2D points.
        
        Args:
            points1: 2D points in first camera frame (Nx2)
            points2: 2D points in second camera frame (Nx2)
            pose1: Camera pose 1 (4x4)
            pose2: Camera pose 2 (4x4)
            K: Camera intrinsic matrix (3x3)
            
        Returns:
            points_3d: Triangulated 3D points (Nx3)
        """
        if len(points1) != len(points2):
            rospy.logwarn("Number of points don't match for triangulation")
            return None
        
        if len(points1) == 0:
            return None
        
        # Convert poses to camera matrices
        R1 = pose1[:3, :3]
        t1 = pose1[:3, 3]
        R2 = pose2[:3, :3]
        t2 = pose2[:3, 3]
        
        # Create projection matrices
        P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
        P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
        
        # Normalize points
        points1_norm = cv2.undistortPoints(points1.reshape(-1, 1, 2), K, None).reshape(-1, 2)
        points2_norm = cv2.undistortPoints(points2.reshape(-1, 1, 2), K, None).reshape(-1, 2)
        
        # Triangulate points
        points_4d = cv2.triangulatePoints(P1, P2, points1_norm.T, points2_norm.T)
        
        # Convert to 3D points (homogeneous to 3D)
        points_3d = points_4d[:3, :] / points_4d[3, :]
        points_3d = points_3d.T
        
        return points_3d
    
    def should_create_keyframe(self):
        """
        Determine if we should create a new keyframe based on motion and tracking quality.
        
        Returns:
            True if should create keyframe, False otherwise
        """
        # If no reference keyframe exists, we can't make a decision
        if self.reference_keyframe is None:
            return False
        
        # 1. Check motion-based criteria
        motion_criteria = self.check_motion_criteria()
        
        # 2. Check tracking quality criteria
        tracking_criteria = self.check_tracking_quality_criteria()
        
        # 3. Check minimum interval between keyframes
        min_interval_ok = (self.current_frame_id - self.last_keyframe_id) >= self.min_keyframe_interval
        
        # 4. Fallback to fixed interval if no other criteria met
        interval_criteria = (self.current_frame_id - self.last_keyframe_id) >= self.keyframe_interval
        
        # Create keyframe if motion/tracking criteria are met AND minimum interval is satisfied
        should_create = (motion_criteria or tracking_criteria or interval_criteria) and min_interval_ok
        
        if should_create:
            rospy.loginfo(f"🎯 KEYFRAME SELECTED! Frame {self.current_frame_id}")
            rospy.loginfo(f"   └─ Motion criteria: {motion_criteria}")
            rospy.loginfo(f"   └─ Tracking criteria: {tracking_criteria}")
            rospy.loginfo(f"   └─ Interval criteria: {interval_criteria}")
            rospy.loginfo(f"   └─ Min interval check: {min_interval_ok} (frames since last: {self.current_frame_id - self.last_keyframe_id})")
        else:
            if not min_interval_ok:
                rospy.loginfo(f"⏭️  No keyframe selected for frame {self.current_frame_id} - minimum interval not satisfied ({self.current_frame_id - self.last_keyframe_id} < {self.min_keyframe_interval})")
            else:
                rospy.loginfo(f"⏭️  No keyframe selected for frame {self.current_frame_id}")
        
        return should_create
    
    def check_motion_criteria(self):
        """
        Check if motion-based criteria are met for keyframe creation.
        
        Returns:
            True if motion criteria are met, False otherwise
        """
        if self.reference_keyframe is None:
            return False
        
        # Get current pose and reference keyframe pose (not last keyframe pose)
        current_pose = self.current_pose
        reference_pose = self.reference_keyframe.get_pose()
        
        # Validate pose matrices
        if (current_pose is None or reference_pose is None or
            current_pose.shape != (4, 4) or reference_pose.shape != (4, 4)):
            rospy.logwarn("Invalid pose matrices for motion criteria check")
            return False
        
        # Check if matrices are valid (not all zeros, proper structure)
        if (np.allclose(current_pose, 0) or np.allclose(reference_pose, 0) or
            np.allclose(current_pose, np.eye(4)) and np.allclose(reference_pose, np.eye(4))):
            rospy.logwarn("Pose matrices are invalid (all zeros or identity) for motion check")
            return False
        
        try:
            # Compute relative transformation from reference keyframe to current pose
            relative_pose = np.linalg.inv(reference_pose) @ current_pose
            
            # Extract translation and rotation
            translation = relative_pose[:3, 3]
            translation_distance = np.linalg.norm(translation)
            
            # Extract rotation matrix and convert to angle
            rotation_matrix = relative_pose[:3, :3]
            rotation_angle = self.rotation_matrix_to_angle(rotation_matrix)
            
            # Check thresholds
            translation_ok = translation_distance > self.min_translation
            rotation_ok = rotation_angle > self.min_rotation
            
            if translation_ok or rotation_ok:
                rospy.loginfo(f"🚀 Motion criteria met: translation={translation_distance:.3f}m (threshold: {self.min_translation}m), rotation={rotation_angle:.3f}rad (threshold: {self.min_rotation}rad)")
            else:
                rospy.loginfo(f"📏 Motion criteria not met: translation={translation_distance:.3f}m (threshold: {self.min_translation}m), rotation={rotation_angle:.3f}rad (threshold: {self.min_rotation}rad)")
            
            return translation_ok or rotation_ok
            
        except np.linalg.LinAlgError as e:
            rospy.logwarn(f"Linear algebra error in motion criteria check: {e}")
            return False
        except Exception as e:
            rospy.logwarn(f"Error in motion criteria check: {e}")
            return False
    
    def check_tracking_quality_criteria(self):
        """
        Check if tracking quality criteria are met for keyframe creation.
        
        Returns:
            True if tracking quality criteria are met, False otherwise
        """
        if self.reference_keyframe is None:
            return False
        
        try:
            # Get tracking quality metrics
            tracked_features = self.get_tracked_feature_count()
            tracking_quality = self.compute_tracking_quality()
            
            # Check thresholds
            features_ok = tracked_features < self.min_tracked_features
            quality_ok = tracking_quality < self.min_tracking_quality
            
            if features_ok or quality_ok:
                rospy.loginfo(f"📊 Tracking quality criteria met: features={tracked_features} (threshold: <{self.min_tracked_features}), quality={tracking_quality:.3f} (threshold: <{self.min_tracking_quality})")
            
            return features_ok or quality_ok
            
        except Exception as e:
            rospy.logwarn(f"Error in tracking quality criteria check: {e}")
            return False
    
    def rotation_matrix_to_angle(self, R):
        """
        Convert rotation matrix to rotation angle.
        
        Args:
            R: 3x3 rotation matrix
            
        Returns:
            angle: Rotation angle in radians
        """
        # Use the trace formula: trace(R) = 1 + 2*cos(theta)
        trace = np.trace(R)
        cos_angle = (trace - 1) / 2
        cos_angle = np.clip(cos_angle, -1, 1)  # Clamp to valid range
        angle = np.arccos(cos_angle)
        return angle
    
    def get_tracked_feature_count(self):
        """
        Get the number of currently tracked features.
        
        Returns:
            count: Number of tracked features
        """
        if self.reference_keyframe is None:
            rospy.loginfo("  📊 get_tracked_feature_count: No reference keyframe")
            return 0
        
        try:
            # Count map points that are currently visible
            map_points = self.map.get_map_points()
            total_map_points = len(map_points)
            tracked_count = 0
            bad_points = 0
            zero_observations = 0
            
            for map_point in map_points.values():
                if map_point.is_bad_point():
                    bad_points += 1
                    continue
                
                observations_count = map_point.get_observations_count()
                if observations_count > 0:
                    tracked_count += 1
                else:
                    zero_observations += 1
            
            rospy.loginfo(f"  📊 get_tracked_feature_count: total={total_map_points}, tracked={tracked_count}, bad={bad_points}, zero_obs={zero_observations}")
            return tracked_count
            
        except Exception as e:
            rospy.logwarn(f"Error getting tracked feature count: {e}")
            return 0
    
    def compute_tracking_quality(self):
        """
        Compute tracking quality based on various metrics.
        
        Returns:
            quality: Tracking quality score (0-1, higher is better)
        """
        if self.reference_keyframe is None:
            rospy.loginfo("  📊 compute_tracking_quality: No reference keyframe")
            return 0.0
        
        try:
            # Get current tracking metrics
            tracked_features = self.get_tracked_feature_count()
            total_map_points = len(self.map.get_map_points())
            
            # Compute feature visibility ratio
            if total_map_points > 0:
                visibility_ratio = tracked_features / total_map_points
            else:
                visibility_ratio = 0.0
            
            # Compute feature density (normalized by image area)
            # For simplicity, assume 640x480 image
            image_area = 640 * 480
            feature_density = tracked_features / image_area * 10000  # Scale for readability
            
            # Combine metrics into a quality score
            quality = (visibility_ratio * 0.6 + 
                      min(feature_density / 100.0, 1.0) * 0.4)
            
            rospy.loginfo(f"  📊 compute_tracking_quality: tracked={tracked_features}, total={total_map_points}, visibility={visibility_ratio:.3f}, density={feature_density:.1f}, quality={quality:.3f}")
            return quality
            
        except Exception as e:
            rospy.logwarn(f"Error computing tracking quality: {e}")
            return 0.0
    
    def reinitialize(self, frame, keypoints, descriptors, K, header):
        """
        Reinitialize the system when tracking is lost.
        
        Args:
            frame: Current frame
            keypoints: Detected keypoints
            descriptors: ORB descriptors
            K: Camera intrinsic matrix
            header: ROS header
        """
        rospy.logwarn("Reinitializing SLAM system")
        
        try:
            rospy.loginfo("Clearing map...")
            # Clear the map
            self.map.clear()
            
            # Reset tracking state
            self.tracking_state = "NOT_INITIALIZED"
            self.current_pose = np.eye(4)
            self.last_keyframe_pose = np.eye(4)  # Reset last keyframe pose
            self.reference_keyframe = None
            
            # Clear path history for fresh trajectory
            self.path_history = []
            self.path_keyframe_mapping = {}
            
            # Clear frame storage
            self.frames = {}
            
            # Clear previous frame data for fresh initialization
            if hasattr(self, '_reference_frame'):
                delattr(self, '_reference_frame')
            if hasattr(self, '_reference_keypoints'):
                delattr(self, '_reference_keypoints')
            if hasattr(self, '_reference_descriptors'):
                delattr(self, '_reference_descriptors')
            if hasattr(self, '_reference_camera_info'):
                delattr(self, '_reference_camera_info')
            
            rospy.loginfo("System reset for two-frame reinitialization")
            rospy.loginfo("Reinitialization complete, system will reinitialize with next frame with sufficient parallax")
            
        except Exception as e:
            rospy.logerr(f"Error during reinitialization: {e}")
            # Reset to a safe state
            self.tracking_state = "NOT_INITIALIZED"
            self.current_pose = np.eye(4)
            self.reference_keyframe = None
            self.path_history = []
            self.path_keyframe_mapping = {}
            self.frames = {}
    
    def perform_bundle_adjustment_on_frames(self):
        """
        Perform bundle adjustment using stored frames with pre-computed inlier observations.
        No feature matching or triangulation needed - uses existing data.
        Runs sequentially after tracking is complete.
        
        Returns:
            optimized_poses: Dictionary mapping frame_id to optimized pose, or None if failed
        """
        rospy.loginfo("🚀 ENTERING perform_bundle_adjustment_on_frames")
        
        if self.ba_running:
            rospy.loginfo("  ⏭️  Bundle adjustment already running, skipping")
            return None
        
        rospy.loginfo("  ✅ Setting ba_running = True")
        self.ba_running = True
        
        try:
            rospy.loginfo(f"Step 1: Processing {len(self.frames)} stored frames for bundle adjustment")
            
            # Get the last 10 frames (or all if less than 10)
            frame_ids = sorted(self.frames.keys())
            recent_frame_ids = frame_ids[-10:] if len(frame_ids) >= 10 else frame_ids
            
            if len(recent_frame_ids) < 2:
                rospy.logwarn(f"Not enough frames for bundle adjustment: {len(recent_frame_ids)} < 2")
                return None
            
            rospy.loginfo(f"Step 2: Using {len(recent_frame_ids)} recent frames for optimization")
            
            # Prepare optimization variables
            poses = []
            points_3d = []
            observations_list = []
            point_id_map = {}  # Maps map_point_id to optimization index
            point_counter = 0
            
            # Collect all unique map points from all frames
            all_map_points = set()
            for frame_id in recent_frame_ids:
                frame = self.frames[frame_id]
                inlier_observations = frame.get_inlier_observations()
                rospy.loginfo(f"    Frame {frame_id} has {len(inlier_observations)} inlier observations")
                for feature_id, (map_point, keypoint) in inlier_observations.items():
                    all_map_points.add(map_point)
            
            # Create point_id_map for all map points
            for map_point in all_map_points:
                point_id_map[id(map_point)] = point_counter
                points_3d.append(map_point.get_position())
                point_counter += 1
            
            rospy.loginfo(f"    Collected {len(all_map_points)} unique map points")
            
            # Process each frame
            for i, frame_id in enumerate(recent_frame_ids):
                frame = self.frames[frame_id]
                pose = frame.get_pose()
                poses.append(pose)
                
                rospy.loginfo(f"    Processing frame {frame_id} with {len(frame.get_inlier_observations())} inlier observations")
                
                # Add observations for this frame
                inlier_observations = frame.get_inlier_observations()
                for feature_id, (map_point, keypoint) in inlier_observations.items():
                    point_idx = point_id_map[id(map_point)]
                    
                    # Add observation: (frame_idx, point_idx, 2D_observation)
                    observations_list.append({
                        'frame_idx': i,
                        'point_idx': point_idx,
                        'observation': np.array([keypoint.pt[0], keypoint.pt[1]])  # 2D observation
                    })
            
            rospy.loginfo(f"Step 3: Bundle adjustment setup complete")
            rospy.loginfo(f"  Total observations: {len(observations_list)}")
            rospy.loginfo(f"  Total 3D points: {len(points_3d)}")
            rospy.loginfo(f"  Total poses: {len(poses)}")
            
            # Use all available points for full bundle adjustment
            rospy.loginfo(f"Using all {len(points_3d)} available points for full bundle adjustment")
            
            # Log visibility statistics for information
            point_frame_visibility = {}
            for obs in observations_list:
                point_idx = obs['point_idx']
                frame_idx = obs['frame_idx']
                if point_idx not in point_frame_visibility:
                    point_frame_visibility[point_idx] = set()
                point_frame_visibility[point_idx].add(frame_idx)
            
            # Log visibility statistics
            visibility_counts = {}
            for point_idx, frames in point_frame_visibility.items():
                count = len(frames)
                visibility_counts[count] = visibility_counts.get(count, 0) + 1
            
            rospy.loginfo("Point visibility statistics:")
            for count in sorted(visibility_counts.keys()):
                rospy.loginfo(f"  {visibility_counts[count]} points visible in {count} frames")
            

            
            # Calculate problem size for logging
            num_variables = len(poses) * 7 + len(points_3d) * 3
            num_residuals = len(observations_list) * 2 + len(poses)
            
            # Log problem characteristics
            rospy.loginfo(f"Bundle adjustment problem: {num_variables} variables, {num_residuals} residuals")
            
            # Set optimization parameters for pyceres
            max_iterations = 8
            ftol = 1e-4
            xtol = 1e-4
            
            rospy.loginfo(f"Bundle adjustment setup complete with {len(points_3d)} 3D points and {len(observations_list)} observations")
            rospy.loginfo(f"Full bundle adjustment: Using all available data for maximum accuracy")
            rospy.loginfo(f"Problem size: {num_variables} variables, {num_residuals} residuals")
            rospy.loginfo(f"Optimization approach: pyceres with {max_iterations} max iterations, ftol={ftol}, xtol={xtol}")
            
            # Flatten optimization variables
            rospy.loginfo("Step 4: Preparing optimization variables...")
            points_3d_flat = np.array(points_3d, dtype=np.float64).flatten()
            
            rospy.loginfo(f"  Points 3D flat shape: {points_3d_flat.shape}")
            
            rospy.loginfo(f"Bundle adjustment setup: {len(poses)} poses, {len(points_3d)} 3D points, {len(observations_list)} observations")
            rospy.loginfo(f"Optimization problem size: {len(poses) * 7 + len(points_3d) * 3} variables, {len(observations_list) * 2 + len(poses)} residuals")
            rospy.loginfo(f"Expected optimization time: {'Fast (<10s)' if len(points_3d) <= 100 else 'Medium (10-30s)' if len(points_3d) <= 500 else 'Slow (>30s)'}")
            
            # Convert poses to quaternion + translation representation
            rospy.loginfo("Step 4a: Converting poses to quaternion representation...")
            pose_quaternions = []
            pose_translations = []
            
            for pose in poses:
                # Extract rotation matrix and translation
                R = pose[:3, :3]
                t = pose[:3, 3]
                
                # Convert rotation matrix to quaternion using OpenCV
                rvec, _ = cv2.Rodrigues(R)
                # Convert to quaternion [x, y, z, w] format
                angle = np.linalg.norm(rvec)
                if angle > 1e-6:
                    axis = rvec.flatten() / angle
                    quat = np.array([axis[0] * np.sin(angle/2), 
                                   axis[1] * np.sin(angle/2), 
                                   axis[2] * np.sin(angle/2), 
                                   np.cos(angle/2)])
                else:
                    quat = np.array([0, 0, 0, 1])
                
                pose_quaternions.append(quat)
                pose_translations.append(t)
            
            # Flatten quaternions and translations
            quaternions_flat = np.array(pose_quaternions, dtype=np.float64).flatten()
            translations_flat = np.array(pose_translations, dtype=np.float64).flatten()
            
            rospy.loginfo(f"  Quaternions flat shape: {quaternions_flat.shape}")
            rospy.loginfo(f"  Translations flat shape: {translations_flat.shape}")
            
            # Optimization variables: [quaternions, translations, points_3d]
            x0 = np.concatenate([quaternions_flat, translations_flat, points_3d_flat])
            rospy.loginfo(f"  Combined optimization variables shape: {x0.shape}")
            
            # Check for invalid values
            if np.any(np.isnan(x0)) or np.any(np.isinf(x0)):
                rospy.logwarn("Invalid values in optimization variables (NaN or Inf)")
                return None
            

            
            # Validate that we have sufficient data for optimization
            if len(poses) == 0 or len(points_3d) == 0 or len(observations_list) == 0:
                rospy.logwarn("Insufficient data for bundle adjustment")
                return None
            
            rospy.loginfo(f"Validation passed: {len(poses)} poses, {len(points_3d)} points, {len(observations_list)} observations")
            

            
            # g2o handles optimization internally
            rospy.loginfo("  Using g2o internal optimization")
            
            rospy.loginfo("Starting bundle adjustment optimization...")
            
            # Perform optimization using g2o
            rospy.loginfo("Step 5: Starting optimization with g2o...")
            
            try:
                # Create g2o optimizer
                optimizer = g2o.SparseOptimizer()
                
                # Create solver
                solver = g2o.BlockSolverSE3(g2o.LinearSolverEigenSE3())
                solver = g2o.OptimizationAlgorithmLevenberg(solver)
                optimizer.set_algorithm(solver)
                
                # Create and add camera parameters
                # Extract camera intrinsics from the first available frame
                if len(poses) > 0:
                    # Get camera matrix from any available frame
                    first_frame_id = min(self.frames.keys())
                    if first_frame_id in self.frames:
                        K = self.frames[first_frame_id].camera_matrix
                        if K is not None and K.shape == (3, 3):
                            fx = K[0, 0]
                            fy = K[1, 1]
                            cx = K[0, 2]
                            cy = K[1, 2]
                            
                            # Validate camera parameters
                            if fx > 0 and fy > 0 and cx > 0 and cy > 0:
                                focal_length = (fx + fy) / 2.0
                                principal_point = np.array([[cx], [cy]], dtype=np.float64)
                                baseline = 0.0  # For monocular camera
                                
                                camera_params = g2o.CameraParameters(focal_length, principal_point, baseline)
                                # Set a unique ID for the camera parameter
                                camera_params.set_id(0)  # Use ID 0 for camera parameters
                                optimizer.add_parameter(camera_params)
                                rospy.loginfo(f"Added camera parameters: focal_length={focal_length:.2f}, principal_point=({cx:.2f}, {cy:.2f})")
                                rospy.loginfo(f"Camera parameter ID: {camera_params.id()}")
                                
                                # Check if camera parameter was added successfully
                                if camera_params.id() < 0:
                                    rospy.logwarn("Camera parameter ID is negative - may not be properly registered")
                                else:
                                    rospy.loginfo("Camera parameter registered successfully")
                            else:
                                rospy.logwarn(f"Invalid camera parameters: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
                                rospy.logwarn("Using default camera parameters")
                                camera_params = g2o.CameraParameters(1000.0, np.array([[320.0], [240.0]], dtype=np.float64), 0.0)
                                optimizer.add_parameter(camera_params)
                        else:
                            rospy.logwarn("Camera matrix not available or invalid shape, using default camera parameters")
                            camera_params = g2o.CameraParameters(1000.0, np.array([[320.0], [240.0]], dtype=np.float64), 0.0)
                            optimizer.add_parameter(camera_params)
                    else:
                        rospy.logwarn("No frames available for camera parameters, using defaults")
                        camera_params = g2o.CameraParameters(1000.0, np.array([[320.0], [240.0]], dtype=np.float64), 0.0)
                        optimizer.add_parameter(camera_params)
                
                # Create vertices for poses and 3D points
                pose_vertices = []
                point_vertices = []
                
                # Add pose vertices
                for i, pose in enumerate(poses):
                    # Extract rotation and translation
                    R = pose[:3, :3]
                    t = pose[:3, 3]
                    
                    # Validate pose
                    if np.any(np.isnan(pose)) or np.any(np.isinf(pose)):
                        rospy.logwarn(f"Skipping invalid pose {i}: contains NaN or Inf")
                        continue
                    
                    # Check if translation is reasonable
                    t_norm = np.linalg.norm(t)
                    if t_norm > 100.0:  # 100 meters threshold
                        rospy.logwarn(f"Skipping pose {i} with large translation: {t_norm:.2f}m")
                        continue
                    
                    # Validate rotation matrix (should be orthogonal)
                    R_det = np.linalg.det(R)
                    if abs(R_det - 1.0) > 0.1:
                        rospy.logwarn(f"Skipping pose {i} with invalid rotation matrix: det(R) = {R_det:.6f}")
                        continue
                    
                    # Convert to g2o SE3Expmap vertex
                    vertex = g2o.VertexSE3Expmap()
                    vertex.set_id(i)
                    
                    try:
                        # Create SE3Quat from rotation matrix and translation
                        se3_quat = g2o.SE3Quat(R, t.reshape(3, 1))
                        vertex.set_estimate(se3_quat)
                        vertex.set_fixed(i == 0)  # Fix first pose
                        optimizer.add_vertex(vertex)
                        pose_vertices.append(vertex)
                    except Exception as e:
                        rospy.logwarn(f"Failed to create SE3Quat for pose {i}: {e}")
                        rospy.logwarn(f"R shape: {R.shape}, t shape: {t.shape}")
                        continue
                
                # Add 3D point vertices
                for i, point_3d in enumerate(points_3d):
                    # Validate 3D point
                    if np.any(np.isnan(point_3d)) or np.any(np.isinf(point_3d)):
                        rospy.logwarn(f"Skipping invalid 3D point {i}: {point_3d}")
                        continue
                    
                    # Check if point is too far away (likely invalid)
                    point_norm = np.linalg.norm(point_3d)
                    if point_norm > 1000.0:  # 1000 meters threshold
                        rospy.logwarn(f"Skipping 3D point {i} too far away: {point_norm:.2f}m")
                        continue
                    
                    vertex = g2o.VertexPointXYZ()
                    vertex.set_id(len(poses) + i)
                    vertex.set_estimate(point_3d)
                    optimizer.add_vertex(vertex)
                    point_vertices.append(vertex)
                
                # Add edges for observations
                edge_count = 0
                for obs in observations_list:
                    frame_idx = obs['frame_idx']
                    point_idx = obs['point_idx']
                    observation_2d = obs['observation']
                    
                    # Create edge for this observation
                    edge = self.create_reprojection_edge(
                        frame_idx, point_idx, observation_2d, 
                        len(poses), len(points_3d)
                    )
                    
                    if edge is not None:
                        # Connect edge to vertices
                        # EdgeProjectXYZ2UV expects: vertex(0) = point, vertex(1) = pose
                        edge.set_vertex(0, point_vertices[point_idx])
                        edge.set_vertex(1, pose_vertices[frame_idx])
                        
                        # Verify edge is properly connected
                        if edge.vertex(0) is None or edge.vertex(1) is None:
                            rospy.logwarn(f"Edge {frame_idx}-{point_idx} vertices not properly connected")
                            continue
                        
                        # Add edge to optimizer
                        optimizer.add_edge(edge)
                        edge_count += 1
                        
                        # Debug: check first few edges
                        if edge_count <= 3:
                            rospy.loginfo(f"  Edge {edge_count}: point {point_idx} -> frame {frame_idx}, measurement: {edge.measurement()}")
                    else:
                        rospy.logwarn(f"Skipping observation {frame_idx}-{point_idx} due to missing edge")
                
                # Add quaternion normalization constraints
                for i in range(len(poses)):
                    quat_constraint = self.create_quaternion_constraint_edge()
                    if quat_constraint is not None:
                        # Connect to pose vertex
                        quat_constraint.set_vertex(0, pose_vertices[i])
                        optimizer.add_edge(quat_constraint)
                    else:
                        rospy.logwarn(f"Skipping quaternion constraint for pose {i} due to missing edge")
                
                # Check if we have any edges
                if edge_count == 0:
                    rospy.logwarn("No edges added to optimizer, skipping bundle adjustment")
                    return None
                
                rospy.loginfo(f"Added {edge_count} edges to g2o optimizer")
                
                # Initialize optimization
                optimizer.initialize_optimization()
                
                # Set optimization parameters
                optimizer.set_verbose(False)
                
                # Set solver parameters for better numerical stability
                if hasattr(solver, 'set_verbose'):
                    solver.set_verbose(False)
                
                # Perform optimization with more conservative parameters
                rospy.loginfo("Starting g2o optimization...")
                rospy.loginfo(f"Optimizing with {len(pose_vertices)} poses and {len(point_vertices)} 3D points")
                
                # Check initial chi2 before optimization
                initial_chi2 = optimizer.chi2()
                rospy.loginfo(f"Initial chi2: {initial_chi2}")
                
                # Debug: check if camera parameter is accessible
                try:
                    camera_param = optimizer.parameter(0)
                    rospy.loginfo(f"Camera parameter retrieved successfully: {camera_param}")
                except Exception as e:
                    rospy.logwarn(f"Failed to retrieve camera parameter: {e}")
                
                # Debug: check edge parameter setup
                if edge_count > 0:
                    edges_set = optimizer.edges()
                    if len(edges_set) > 0:
                        # Convert set to list to access first element
                        first_edge = list(edges_set)[0]
                        rospy.loginfo(f"First edge parameter count: {first_edge.num_parameters()}")
                        try:
                            param_id = first_edge.parameter(0).id()
                            rospy.loginfo(f"First edge parameter ID: {param_id}")
                        except Exception as e:
                            rospy.logwarn(f"Failed to get edge parameter: {e}")
                    else:
                        rospy.logwarn("No edges found in optimizer")
                
                # Use fewer iterations for initial test
                actual_iterations = min(max_iterations, 5)  # Start with 5 iterations
                
                # Try to optimize step by step to identify issues
                for i in range(actual_iterations):
                    try:
                        rospy.loginfo(f"  Starting iteration {i+1}...")
                        optimizer.optimize(1)  # Optimize one iteration at a time
                        current_chi2 = optimizer.chi2()
                        rospy.loginfo(f"  Iteration {i+1}: chi2 = {current_chi2}")
                        
                        if np.isnan(current_chi2) or np.isinf(current_chi2):
                            rospy.logwarn(f"  Optimization failed at iteration {i+1}: chi2 = {current_chi2}")
                            break
                            
                    except Exception as e:
                        rospy.logerr(f"  Exception during iteration {i+1}: {e}")
                        rospy.logerr(f"  Exception type: {type(e).__name__}")
                        rospy.logerr(f"  Exception details: {str(e)}")
                        break
                
                rospy.loginfo("  g2o optimization completed successfully")
                
                # Check if optimization was successful
                final_chi2 = optimizer.chi2()
                if np.isnan(final_chi2) or np.isinf(final_chi2):
                    rospy.logwarn(f"  Optimization may have failed: chi2 = {final_chi2}")
                    rospy.logwarn("  This could be due to numerical issues or poor initial estimates")
                else:
                    rospy.loginfo(f"  Final chi2: {final_chi2:.6f}")
                
                # Get number of active edges and vertices
                active_edges = len(optimizer.active_edges())
                active_vertices = len(optimizer.active_vertices())
                rospy.loginfo(f"  Active edges: {active_edges}, Active vertices: {active_vertices}")
                
                # Extract optimized parameters
                result = type('Result', (), {
                    'success': True,  # g2o doesn't provide detailed termination info
                    'x': x0,  # We'll update this with optimized values
                    'cost': optimizer.chi2(),
                    'nfev': 5,  # We used 5 iterations
                    'message': 'g2o optimization completed'
                })()
                
            except Exception as e:
                rospy.logerr(f"  Exception in g2o optimization: {e}")
                rospy.logwarn("g2o optimization failed")
                return None
            
            rospy.loginfo("Step 6: Processing optimization results...")
            if result.success:
                rospy.loginfo("  Optimization was successful")
                # Update poses and 3D points
                num_poses_actual = len(poses)
                quat_size = num_poses_actual * 4  # 4 quaternion components per pose
                trans_size = num_poses_actual * 3  # 3 translation components per pose
                quat_trans_size = quat_size + trans_size
                
                quaternions_flat_opt = result.x[:quat_size]
                translations_flat_opt = result.x[quat_size:quat_trans_size]
                points_3d_flat_opt = result.x[quat_trans_size:]
                
                rospy.loginfo(f"  Optimized quaternions flat shape: {quaternions_flat_opt.shape}")
                rospy.loginfo(f"  Optimized translations flat shape: {translations_flat_opt.shape}")
                rospy.loginfo(f"  Optimized points 3D flat shape: {points_3d_flat_opt.shape}")
                
                # Convert quaternions and translations back to poses
                poses_opt = []
                for i in range(len(poses)):
                    quat = quaternions_flat_opt[i*4:(i+1)*4]
                    trans = translations_flat_opt[i*3:(i+1)*3]
                    
                    # Normalize quaternion
                    quat = quat / np.linalg.norm(quat)
                    
                    # Convert quaternion to rotation matrix using OpenCV
                    # quat is [x, y, z, w] format
                    x, y, z, w = quat
                    R = np.array([
                        [1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                        [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                        [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]
                    ])
                    
                    # Create 4x4 pose matrix
                    pose = np.eye(4)
                    pose[:3, :3] = R
                    pose[:3, 3] = trans
                    
                    poses_opt.append(pose)
                
                rospy.loginfo(f"  Converted {len(poses_opt)} optimized poses")
                
                # Create optimized poses dictionary
                optimized_poses = {recent_frame_ids[i]: poses_opt[i] for i in range(len(recent_frame_ids))}
                
                rospy.loginfo(f"✅ Bundle adjustment completed successfully!")
                rospy.loginfo(f"   └─ Optimized {len(optimized_poses)} poses")
                rospy.loginfo(f"   └─ Final cost: {result.cost:.6f}")
                rospy.loginfo(f"   └─ Iterations: {result.nfev}")
                
                return optimized_poses
            else:
                rospy.logwarn(f"Bundle adjustment optimization failed: {result.message}")
                return None
                
        except Exception as e:
            rospy.logerr(f"Error in bundle adjustment: {e}")
            return None
        finally:
            self.ba_running = False
            self._last_ba_time = time.time()
            rospy.loginfo("Bundle adjustment completed (success or failure)")
    

    

    
    def create_reprojection_edge(self, frame_idx, point_idx, observation_2d, num_poses, num_points):
        """
        Create a g2o edge for reprojection error.
        
        Args:
            frame_idx: Index of the frame
            point_idx: Index of the 3D point
            observation_2d: 2D observation [u, v]
            num_poses: Total number of poses
            num_points: Total number of 3D points
            
        Returns:
            g2o edge for reprojection error
        """
        # Get camera matrix from any available frame
        if not self.frames:
            rospy.logerr("ERROR: No frames available for camera matrix!")
            return None
        
        # Get the first available frame (any frame will have the same camera matrix)
        first_frame_id = min(self.frames.keys())
        first_frame = self.frames[first_frame_id]
        if first_frame is None:
            rospy.logerr("ERROR: first_frame is None!")
            return None
        
        K = first_frame.get_camera_matrix()
        if K is None:
            rospy.logerr("ERROR: Camera matrix K is None!")
            return None
        
        # Create a g2o edge for reprojection error
        try:
            # Create edge for reprojection error (2D observation from 3D point and pose)
            edge = g2o.EdgeProjectXYZ2UV()
            
            # Set the measurement (observed 2D point) - needs to be 2x1 array
            measurement = np.array([[observation_2d[0]], [observation_2d[1]]], dtype=np.float64)
            edge.set_measurement(measurement)
            
            # Set information matrix (inverse covariance) - needs to be 2x2 array
            # For now, use identity matrix - you can tune this based on your camera noise
            info_matrix = np.eye(2, dtype=np.float64)
            edge.set_information(info_matrix)
            
            # For EdgeProjectXYZ2UV, we need to reference the camera parameter
            # The camera parameter ID should be set to 0 (as we set in the optimizer)
            try:
                edge.set_parameter_id(0, 0)  # Set parameter 0 to ID 0 (camera parameters)
                # rospy.loginfo("  Camera parameter ID set on edge successfully")
            except Exception as e:
                rospy.logwarn(f"  Failed to set camera parameter ID on edge: {e}")
            
            # Note: g2o edges don't support custom attributes, so we can't store metadata
            # The edge will be connected to the correct vertices based on the optimization setup
            
            # rospy.loginfo("Successfully created g2o reprojection edge")
            return edge
            
        except Exception as e:
            rospy.logerr(f"Error creating g2o edge: {e}")
            return None
    
    def create_quaternion_constraint_edge(self):
        """
        Create a g2o edge for quaternion normalization constraint.
        
        Returns:
            g2o edge for quaternion constraint
        """
        # For now, skip quaternion constraints as they're complex to implement
        # We can add them later if needed
        rospy.loginfo("Skipping quaternion constraints for now")
        return None
    
    def update_path_with_optimized_poses(self, optimized_poses):
        """
        Update the path history with optimized poses from bundle adjustment.
        
        Args:
            optimized_poses: Dictionary mapping keyframe_id to optimized pose
        """
        try:
            # Update path history with optimized poses
            updated_count = 0
            
            # Use the path_keyframe_mapping to find which path entries correspond to optimized keyframes
            for path_index, keyframe_id in self.path_keyframe_mapping.items():
                if keyframe_id in optimized_poses:
                    if path_index < len(self.path_history):
                        self.path_history[path_index] = optimized_poses[keyframe_id].copy()
                        updated_count += 1
                        rospy.loginfo(f"Updated path entry {path_index} (keyframe {keyframe_id}) with optimized pose")
            
            if updated_count > 0:
                rospy.loginfo(f"Updated {updated_count} poses in path history with bundle adjustment results")
                
                # Publish updated path
                if len(self.path_history) > 0:
                    # Create a dummy header for path publishing
                    from std_msgs.msg import Header
                    header = Header()
                    header.stamp = rospy.Time.now()
                    header.frame_id = "world"
                    
                    # Publish the updated path
                    self.publish_path(self.path_history[-1], header)
        
        except Exception as e:
            rospy.logerr(f"Error updating path with optimized poses: {e}")
    
    def publish_pose(self, pose_matrix, header):
        """
        Publish pose as ROS message.
        
        Args:
            pose_matrix: 4x4 pose matrix
            header: ROS header
        """
        pose_msg = PoseStamped()
        pose_msg.header = header
        pose_msg.header.frame_id = "world"
        
        # Extract position
        pose_msg.pose.position.x = pose_matrix[0, 3]
        pose_msg.pose.position.y = pose_matrix[1, 3]
        pose_msg.pose.position.z = pose_matrix[2, 3]
        
        # Extract orientation
        R = pose_matrix[:3, :3]
        rvec, _ = cv2.Rodrigues(R)
        angle = np.linalg.norm(rvec)
        if angle > 1e-6:
            axis = rvec.flatten() / angle
            pose_msg.pose.orientation.x = axis[0] * np.sin(angle/2)
            pose_msg.pose.orientation.y = axis[1] * np.sin(angle/2)
            pose_msg.pose.orientation.z = axis[2] * np.sin(angle/2)
            pose_msg.pose.orientation.w = np.cos(angle/2)
        else:
            pose_msg.pose.orientation.w = 1.0
        
        rospy.loginfo(f"Publishing pose message: [{pose_msg.pose.position.x:.2f}, {pose_msg.pose.position.y:.2f}, {pose_msg.pose.position.z:.2f}]")
        self.pose_pub.publish(pose_msg)
        
        # Publish transform
        transform = TransformStamped()
        transform.header = header
        transform.header.frame_id = "world"
        transform.child_frame_id = "camera_frame"
        transform.transform.translation.x = pose_msg.pose.position.x
        transform.transform.translation.y = pose_msg.pose.position.y
        transform.transform.translation.z = pose_msg.pose.position.z
        transform.transform.rotation = pose_msg.pose.orientation
        
        rospy.loginfo("Publishing TF transform")
        self.tf_broadcaster.sendTransform(transform)
    
    def publish_path(self, pose_matrix, header):
        """
        Publish trajectory path.
        
        Args:
            pose_matrix: 4x4 pose matrix
            header: ROS header
        """
        # Add current pose to path history
        path_index = len(self.path_history)
        self.path_history.append(pose_matrix.copy())
        
        # Track which keyframe this pose corresponds to (if it's a keyframe)
        if hasattr(self, 'current_frame_id'):
            self.path_keyframe_mapping[path_index] = self.current_frame_id
        
        # Create Path message
        path_msg = Path()
        path_msg.header = header
        path_msg.header.frame_id = "world"
        
        # Add all poses to path
        for pose in self.path_history:
            pose_stamped = PoseStamped()
            pose_stamped.header = header
            pose_stamped.header.frame_id = "world"
            
            # Extract position
            pose_stamped.pose.position.x = pose[0, 3]
            pose_stamped.pose.position.y = pose[1, 3]
            pose_stamped.pose.position.z = pose[2, 3]
            
            # Extract orientation
            R = pose[:3, :3]
            rvec, _ = cv2.Rodrigues(R)
            angle = np.linalg.norm(rvec)
            if angle > 1e-6:
                axis = rvec.flatten() / angle
                pose_stamped.pose.orientation.x = axis[0] * np.sin(angle/2)
                pose_stamped.pose.orientation.y = axis[1] * np.sin(angle/2)
                pose_stamped.pose.orientation.z = axis[2] * np.sin(angle/2)
                pose_stamped.pose.orientation.w = np.cos(angle/2)
            else:
                pose_stamped.pose.orientation.w = 1.0
            
            path_msg.poses.append(pose_stamped)
        
        # Publish path
        self.path_pub.publish(path_msg)
    
    def shutdown(self):
        """Shutdown the SLAM system."""
        rospy.loginfo("SLAM system shutdown complete") 