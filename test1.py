import cv2
import numpy as np
import sounddevice as sd
import threading
import time
import math
from pydub import AudioSegment
from scipy import signal
from HandTrackingModule import handDetector

class SmoothHandMusicController:
    def __init__(self, music_file="music.mp3"):
        """
        Initialize the smooth hand music controller with real-time pitch shifting
        """
        print("Loading audio file...")
        
        # Load audio with pydub
        self.audio_segment = AudioSegment.from_mp3(music_file)
        
        # Convert to numpy array for processing
        self.sample_rate = self.audio_segment.frame_rate
        self.audio_data = np.array(self.audio_segment.get_array_of_samples(), dtype=np.float32)
        
        # Handle stereo audio
        if self.audio_segment.channels == 2:
            self.audio_data = self.audio_data.reshape(-1, 2)
            self.channels = 2
        else:
            self.audio_data = self.audio_data.reshape(-1, 1)
            self.channels = 1
        
        # Normalize audio
        max_val = np.max(np.abs(self.audio_data))
        if max_val > 0:
            self.audio_data = self.audio_data / max_val
        
        print(f"Audio loaded: {len(self.audio_data)} samples, {self.sample_rate}Hz, {self.channels} channel(s)")
        
        # Playback variables
        self.current_position = 0.0  # Use float for smooth position tracking
        self.is_playing = False
        self.volume = 0.5
        self.pitch_factor = 1.0
        self.target_pitch = 1.0
        
        # Hand tracking
        self.detector = handDetector(maxHands=2, detectionCon=0.7, trackCon=0.7)
        
        # Control parameters
        self.volume_min = 0.0   # 0%
        self.volume_max = 2.0   # 200%
        self.pitch_min = 0.5    # Half speed
        self.pitch_max = 2.0    # Double speed
        
        # Smoothing parameters
        self.volume_smoothing = 0.15
        self.pitch_smoothing = 0.08  # Slower pitch smoothing for stability
        self.pitch_change_threshold = 0.02  # Only update if change is significant
        
        # Audio streaming
        self.buffer_size = 1024
        self.stream = None
        self.running = False
        
        # Pitch shifting buffers
        self.overlap_buffer = np.zeros((self.buffer_size // 4, self.channels))
        
        print("Controller initialized successfully!")
    
    def interpolate_audio(self, start_pos, length, pitch_factor):
        """
        Interpolate audio data with pitch shifting using high-quality resampling
        """
        try:
            # Calculate the actual samples needed from original audio
            samples_needed = int(length * pitch_factor)
            
            # Handle position wrapping
            if start_pos + samples_needed >= len(self.audio_data):
                # Wrap around to beginning
                remaining = len(self.audio_data) - int(start_pos)
                if remaining > 0:
                    chunk1 = self.audio_data[int(start_pos):int(start_pos) + remaining]
                    chunk2 = self.audio_data[:samples_needed - remaining]
                    audio_chunk = np.vstack([chunk1, chunk2])
                else:
                    audio_chunk = self.audio_data[:samples_needed]
                    start_pos = 0
            else:
                audio_chunk = self.audio_data[int(start_pos):int(start_pos) + samples_needed]
            
            # If we don't have enough samples, pad with zeros
            if len(audio_chunk) < samples_needed:
                padding = np.zeros((samples_needed - len(audio_chunk), self.channels))
                audio_chunk = np.vstack([audio_chunk, padding])
            
            # High-quality resampling for pitch shifting
            if pitch_factor != 1.0 and len(audio_chunk) > 0:
                # Use scipy's resample for better quality
                resampled_length = length
                if len(audio_chunk) > 1:
                    # Resample each channel separately
                    resampled_chunk = np.zeros((resampled_length, self.channels))
                    for ch in range(self.channels):
                        resampled_chunk[:, ch] = signal.resample(
                            audio_chunk[:, ch], resampled_length
                        )
                    audio_chunk = resampled_chunk
                else:
                    audio_chunk = np.zeros((resampled_length, self.channels))
            
            # Ensure we have the right length
            if len(audio_chunk) > length:
                audio_chunk = audio_chunk[:length]
            elif len(audio_chunk) < length:
                padding = np.zeros((length - len(audio_chunk), self.channels))
                audio_chunk = np.vstack([audio_chunk, padding])
            
            return audio_chunk.astype(np.float32)
            
        except Exception as e:
            print(f"Error in interpolate_audio: {e}")
            return np.zeros((length, self.channels), dtype=np.float32)
    
    def audio_callback(self, outdata, frames, time_info, status):
        """
        Real-time audio callback with smooth pitch shifting
        """
        if status:
            print(f"Audio status: {status}")
        
        if not self.is_playing:
            outdata.fill(0)
            return
        
        try:
            # Smooth pitch transitions
            pitch_diff = self.target_pitch - self.pitch_factor
            if abs(pitch_diff) > self.pitch_change_threshold:
                self.pitch_factor += pitch_diff * self.pitch_smoothing
            
            # Get audio chunk with current pitch
            audio_chunk = self.interpolate_audio(
                self.current_position, frames, self.pitch_factor
            )
            
            # Apply volume
            audio_chunk *= self.volume
            
            # Ensure output shape matches
            if self.channels == 1:
                # Mono to stereo
                outdata[:, 0] = audio_chunk[:, 0]
                outdata[:, 1] = audio_chunk[:, 0]
            else:
                # Stereo
                outdata[:] = audio_chunk
            
            # Update position based on pitch factor
            self.current_position += frames * self.pitch_factor
            
            # Handle looping
            if self.current_position >= len(self.audio_data):
                self.current_position = self.current_position % len(self.audio_data)
                
        except Exception as e:
            print(f"Error in audio callback: {e}")
            outdata.fill(0)
    
    def start_audio_stream(self):
        """Start the audio stream"""
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=2,  # Always output stereo
                callback=self.audio_callback,
                blocksize=self.buffer_size,
                latency='low'
            )
            self.stream.start()
            self.running = True
            print("Audio stream started successfully!")
        except Exception as e:
            print(f"Error starting audio stream: {e}")
    
    def stop_audio_stream(self):
        """Stop the audio stream"""
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
    
    def calculate_distance(self, point1, point2):
        """Calculate distance between two points"""
        return math.sqrt((point1[1] - point2[1])**2 + (point1[2] - point2[2])**2)
    
    def get_pinch_distance(self, landmarks):
        """
        Calculate the distance between thumb tip and index finger tip
        Returns normalized pinch distance (0 = touching, 1 = far apart)
        """
        if len(landmarks) < 9:
            return 0.5
        
        # Get thumb tip (landmark 4) and index finger tip (landmark 8)
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        # Calculate distance between thumb and index finger tips
        pinch_distance = self.calculate_distance(thumb_tip, index_tip)
        
        # Normalize the distance (adjust these values based on testing)
        # Typical pinch distances: 0-15 pixels (close), 15-100 pixels (normal range)
        min_distance = 15   # When fingers are close together (tighter threshold)
        max_distance = 100  # When fingers are far apart (smaller range for more sensitivity)
        
        # Clamp and normalize to 0-1 range
        normalized_distance = (pinch_distance - min_distance) / (max_distance - min_distance)
        normalized_distance = max(0.0, min(1.0, normalized_distance))
        
        return normalized_distance
    
    def is_hand_visible_and_stable(self, landmarks):
        """
        Check if the hand is visible and in a stable position for control
        """
        if len(landmarks) < 21:
            return False
        
        # Check if key landmarks are present and reasonable
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        wrist = landmarks[0]
        
        # Basic sanity checks - make sure hand is reasonably positioned
        # (You can adjust these thresholds based on your camera setup)
        thumb_distance = self.calculate_distance(wrist, thumb_tip)
        index_distance = self.calculate_distance(wrist, index_tip)
        
        # Hand should be reasonably sized (not too close or far from camera)
        if thumb_distance < 30 or thumb_distance > 300:
            return False
        if index_distance < 30 or index_distance > 300:
            return False
            
        return True
    
    def control_volume_with_left_hand(self, landmarks, img_height):
        """Control volume based on left hand pinch gesture"""
        if not self.is_hand_visible_and_stable(landmarks):
            return
        
        # Get pinch distance (0 = fingers together, 1 = fingers apart)
        pinch_ratio = self.get_pinch_distance(landmarks)
        
        # Map pinch distance to volume range (0% to 200%)
        # Close pinch = low volume, wide pinch = high volume
        target_volume = self.volume_min + (pinch_ratio * (self.volume_max - self.volume_min))
        
        # Smooth volume transitions
        self.volume += (target_volume - self.volume) * self.volume_smoothing
        
        # Ensure volume doesn't go below 0
        self.volume = max(0.0, self.volume)
    
    def control_pitch_with_right_hand(self, landmarks, img_height):
        """Control pitch based on right hand pinch gesture with rate limiting"""
        if not self.is_hand_visible_and_stable(landmarks):
            return

        # Get pinch distance (0 = fingers together, 1 = fingers apart)
        pinch_ratio = self.get_pinch_distance(landmarks)
        
        # Map pinch distance to pitch range (0.5x to 2.0x)
        # Close pinch = low pitch, wide pinch = high pitch
        new_target_pitch = self.pitch_min + (pinch_ratio * (self.pitch_max - self.pitch_min))
        
        # Very aggressive pitch changes for maximum audibility
        max_pitch_change = 0.2  # Increased from 0.1 for even more responsive pitch
        pitch_diff = new_target_pitch - self.target_pitch
        
        if abs(pitch_diff) > max_pitch_change:
            pitch_diff = max_pitch_change if pitch_diff > 0 else -max_pitch_change
        
        self.target_pitch += pitch_diff
        self.target_pitch = max(self.pitch_min, min(self.pitch_max, self.target_pitch))
    
    def draw_pinch_indicators(self, img, allHands):
        """Draw pinch distance indicators for each hand"""
        for hand in allHands:
            handLabel = hand["label"]
            landmarks = hand["landmarks"]
            
            if len(landmarks) < 9:
                continue
            
            # Get thumb and index finger positions
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            
            # Draw line between thumb and index finger
            color = (0, 255, 0) if handLabel == "Left" else (255, 0, 0)
            cv2.line(img, (thumb_tip[1], thumb_tip[2]), (index_tip[1], index_tip[2]), color, 3)
            
            # Draw circles on fingertips
            cv2.circle(img, (thumb_tip[1], thumb_tip[2]), 8, color, -1)
            cv2.circle(img, (index_tip[1], index_tip[2]), 8, color, -1)
            
            # Calculate and display pinch distance
            pinch_distance = self.calculate_distance(thumb_tip, index_tip)
            pinch_ratio = self.get_pinch_distance(landmarks)
            
            # Display pinch info
            text_x = thumb_tip[1] - 50
            text_y = thumb_tip[2] - 30
            cv2.putText(img, f"{handLabel}", (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(img, f"Pinch: {pinch_ratio:.2f}", (text_x, text_y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    def draw_ui(self, img):
        """Draw the user interface"""
        height, width = img.shape[:2]
        
        # Control zones - make them larger for pinch gestures
        zone_width = 200
        zone_margin = 30
        zone_height = height - 150
        
        # Volume zone (left)
        vol_x1 = zone_margin
        vol_x2 = vol_x1 + zone_width
        vol_y1 = 80
        vol_y2 = vol_y1 + zone_height
        
        cv2.rectangle(img, (vol_x1, vol_y1), (vol_x2, vol_y2), (0, 255, 0), 3)
        cv2.putText(img, "VOLUME (LEFT PINCH)", (vol_x1 + 10, vol_y1 - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "Close=0% | Open=200%", (vol_x1 + 10, vol_y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Volume indicator
        if self.volume_max > self.volume_min:
            vol_fill_height = int((self.volume - self.volume_min) / 
                                 (self.volume_max - self.volume_min) * zone_height)
            vol_fill_y = vol_y2 - vol_fill_height
            cv2.rectangle(img, (vol_x1 + 5, vol_fill_y), (vol_x2 - 5, vol_y2), 
                         (0, 255, 0), -1)
        
        # Pitch zone (right)
        pitch_x1 = width - zone_margin - zone_width
        pitch_x2 = pitch_x1 + zone_width
        pitch_y1 = 80
        pitch_y2 = pitch_y1 + zone_height
        
        cv2.rectangle(img, (pitch_x1, pitch_y1), (pitch_x2, pitch_y2), (255, 0, 0), 3)
        cv2.putText(img, "PITCH (RIGHT PINCH)", (pitch_x1 + 10, pitch_y1 - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(img, "Close=0.5x | Open=2.0x", (pitch_x1 + 10, pitch_y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Pitch indicator
        pitch_fill_height = int((self.pitch_factor - self.pitch_min) / 
                               (self.pitch_max - self.pitch_min) * zone_height)
        pitch_fill_y = pitch_y2 - pitch_fill_height
        cv2.rectangle(img, (pitch_x1 + 5, pitch_fill_y), (pitch_x2 - 5, pitch_y2), 
                     (255, 0, 0), -1)
        
        # Display values
        cv2.putText(img, f"Volume: {self.volume:.1f}x ({self.volume*100:.0f}%)", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, f"Pitch: {self.pitch_factor:.2f}x", 
                   (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Show target if different
        if abs(self.target_pitch - self.pitch_factor) > 0.01:
            cv2.putText(img, f"Target: {self.target_pitch:.2f}x", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Status
        status_color = (0, 255, 0) if self.is_playing else (0, 0, 255)
        status_text = "PLAYING (PINCH CONTROL)" if self.is_playing else "PAUSED"
        cv2.putText(img, f"Status: {status_text}", (10, 135), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Instructions
        instructions = [
            "👌 PINCH your thumb and index finger to control!",
            "🟢 Left hand: Volume (0% to 200%)",
            "🔴 Right hand: Pitch (0.5x to 2.0x)",
            "SPACE: Play/Pause | Q: Quit"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(img, instruction, (10, height - 90 + i * 22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    
    def toggle_playback(self):
        """Toggle music playback"""
        self.is_playing = not self.is_playing
        if self.is_playing:
            print("Music playing (smooth mode)")
        else:
            print("Music paused")
    
    def run(self):
        """Main application loop"""
        # Start audio stream
        print("Starting smooth audio stream...")
        self.start_audio_stream()
        
        # Initialize camera
        cap = None
        for camera_index in [0, 1, 2]:
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                print(f"Successfully opened camera at index {camera_index}")
                break
            cap.release()
        
        if cap is None or not cap.isOpened():
            print("Error: Could not open any camera")
            self.stop_audio_stream()
            return
        
        print("\n🎵 PINCH Music Controller! 🎵")
        print("=" * 50)
        print("� USE PINCH GESTURES TO CONTROL!")
        print("🟢 Left hand PINCH: Volume (0% to 200%)")
        print("🔴 Right hand PINCH: Pitch (0.5x to 2.0x)")
        print("🤏 Close pinch = Low value")
        print("🖐️ Open pinch = High value")
        print("💡 Smooth real-time control!")
        print("=" * 50)
        
        try:
            while True:
                success, img = cap.read()
                
                if not success or img is None:
                    print("Error: Could not read frame from camera")
                    break
                
                height, width = img.shape[:2]
                
                # Process hands
                img = self.detector.findHands(img, draw=True)
                allHands = self.detector.findAllHands(img, draw=True)
                
                # Process each detected hand
                for hand in allHands:
                    handLabel = hand["label"]
                    landmarks = hand["landmarks"]
                    
                    if handLabel == "Left":
                        self.control_volume_with_left_hand(landmarks, height)
                    elif handLabel == "Right":
                        self.control_pitch_with_right_hand(landmarks, height)
                    else:
                        # If hand label is unclear, try both based on position
                        # Left side of screen = volume, right side = pitch
                        hand_x = landmarks[9][1] if len(landmarks) > 9 else width // 2
                        if hand_x < width // 2:
                            self.control_volume_with_left_hand(landmarks, height)
                        else:
                            self.control_pitch_with_right_hand(landmarks, height)
                
                # Draw pinch indicators
                self.draw_pinch_indicators(img, allHands)
                
                # Draw UI
                self.draw_ui(img)
                
                # Display
                cv2.imshow("Pinch Music Controller", img)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    self.toggle_playback()
        
        except KeyboardInterrupt:
            print("Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            self.stop_audio_stream()
            print("Smooth controller stopped!")

def main():
    controller = SmoothHandMusicController("music.mp3")
    controller.run()

if __name__ == "__main__":
    main()
