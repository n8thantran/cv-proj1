import cv2
import numpy as np
import sounddevice as sd
import threading
import time
import math
from pydub import AudioSegment
from scipy import signal
from scipy.fft import fft
from HandTrackingModule import handDetector

class AdvancedHandMusicController:
    def __init__(self, music_file="music.mp3"):
        """
        Initialize the advanced hand music controller with distance-based volume and pinch controls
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
        self.current_position = 0.0
        self.is_playing = False
        self.volume = 0.5
        self.speed = 1.0  # Speed control (was pitch_factor)
        self.target_speed = 1.0
        self.pitch_hz = 440.0  # Pitch in Hz
        self.target_pitch_hz = 440.0
        
        # Hand tracking
        self.detector = handDetector(maxHands=2, detectionCon=0.7, trackCon=0.7)
        
        # Control parameters
        self.volume_min = 0.0
        self.volume_max = 2.0
        self.speed_min = 0.5    # Minimum speed (left hand pinch)
        self.speed_max = 2.0    # Maximum speed (left hand pinch)
        self.pitch_min_hz = 150.0  # Much lower minimum pitch in Hz (right hand pinch)
        self.pitch_max_hz = 1200.0  # Much higher maximum pitch in Hz (right hand pinch)
        
        # Distance control parameters for volume
        self.hand_distance_min = 50   # Minimum distance between hands
        self.hand_distance_max = 400  # Maximum distance between hands
        
        # Smoothing parameters
        self.volume_smoothing = 0.15
        self.speed_smoothing = 0.08
        self.pitch_smoothing = 0.1
        self.speed_change_threshold = 0.02
        self.pitch_change_threshold = 5.0  # Hz
        
        # Pitch shift parameters
        self.pitch_shift_factor = 1.0  # Multiplier for pitch (1.0 = no change)
        self.target_pitch_shift_factor = 1.0
        
        # Audio streaming
        self.buffer_size = 1024
        self.stream = None
        self.running = False
        
        # Audio visualization
        self.current_audio_chunk = np.zeros(self.buffer_size)
        self.audio_spectrum = np.zeros(32)  # 32 frequency bars
        self.spectrum_smoothing = 0.7  # Smoothing factor for visualization
        
        # Music visualization
        self.music_position = 0.0
        self.music_duration = len(self.audio_data) / self.sample_rate
        
        print("Advanced controller initialized successfully!")
    
    def calculate_distance(self, point1, point2):
        """Calculate distance between two points"""
        return math.sqrt((point1[1] - point2[1])**2 + (point1[2] - point2[2])**2)
    
    def get_hand_centers(self, allHands):
        """Get the center points of both hands based on midpoint of thumb-index lines"""
        left_center = None
        right_center = None
        
        for hand in allHands:
            handLabel = hand["label"]
            landmarks = hand["landmarks"]
            
            if len(landmarks) >= 21:
                # Calculate center based on midpoint between thumb tip and index tip
                thumb_tip = landmarks[4]  # thumb tip
                index_tip = landmarks[8]  # index finger tip
                center_x = (thumb_tip[1] + index_tip[1]) // 2
                center_y = (thumb_tip[2] + index_tip[2]) // 2
                
                if handLabel == "Left":
                    left_center = (center_x, center_y)
                elif handLabel == "Right":
                    right_center = (center_x, center_y)
        
        return left_center, right_center
    
    def get_hand_distance(self, allHands):
        """Calculate distance between both hands for volume control"""
        left_center, right_center = self.get_hand_centers(allHands)
        
        if left_center is None or right_center is None:
            return None
        
        distance = math.sqrt((left_center[0] - right_center[0])**2 + 
                           (left_center[1] - right_center[1])**2)
        return distance
    
    def get_pinch_distance(self, landmarks):
        """Calculate the distance between thumb tip and index finger tip"""
        if len(landmarks) < 9:
            return 0.5
        
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        pinch_distance = self.calculate_distance(thumb_tip, index_tip)
        
        # Normalize the distance
        min_distance = 15
        max_distance = 100
        
        normalized_distance = (pinch_distance - min_distance) / (max_distance - min_distance)
        normalized_distance = max(0.0, min(1.0, normalized_distance))
        
        return normalized_distance
    
    def apply_pitch_shift(self, audio_chunk, pitch_factor):
        """Apply pitch shifting to audio chunk using simple time-stretching approach"""
        if pitch_factor == 1.0 or len(audio_chunk) == 0:
            return audio_chunk
        
        try:
            # Simple pitch shifting using resampling
            # This changes both pitch and speed, so we compensate
            
            # First, resample to change pitch (this also changes speed)
            new_length = int(len(audio_chunk) / pitch_factor)
            if new_length < 1:
                new_length = 1
            
            pitched_chunk = np.zeros((new_length, self.channels))
            
            for ch in range(self.channels):
                if len(audio_chunk) > 1:
                    pitched_chunk[:, ch] = signal.resample(audio_chunk[:, ch], new_length)
                else:
                    pitched_chunk[:, ch] = audio_chunk[:, ch]
            
            # Then stretch back to original length to maintain timing
            if len(pitched_chunk) != len(audio_chunk):
                final_chunk = np.zeros((len(audio_chunk), self.channels))
                for ch in range(self.channels):
                    if len(pitched_chunk) > 1:
                        final_chunk[:, ch] = signal.resample(pitched_chunk[:, ch], len(audio_chunk))
                    else:
                        final_chunk[:, ch] = pitched_chunk[:, ch]
                return final_chunk
            else:
                return pitched_chunk
                
        except Exception as e:
            print(f"Error in pitch shift: {e}")
            return audio_chunk

    def interpolate_audio(self, start_pos, length, speed_factor):
        """Interpolate audio data with speed shifting"""
        try:
            samples_needed = int(length * speed_factor)
            
            if start_pos + samples_needed >= len(self.audio_data):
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
            
            if len(audio_chunk) < samples_needed:
                padding = np.zeros((samples_needed - len(audio_chunk), self.channels))
                audio_chunk = np.vstack([audio_chunk, padding])
            
            # High-quality resampling for speed shifting
            if speed_factor != 1.0 and len(audio_chunk) > 0:
                resampled_length = length
                if len(audio_chunk) > 1:
                    resampled_chunk = np.zeros((resampled_length, self.channels))
                    for ch in range(self.channels):
                        resampled_chunk[:, ch] = signal.resample(
                            audio_chunk[:, ch], resampled_length
                        )
                    audio_chunk = resampled_chunk
                else:
                    audio_chunk = np.zeros((resampled_length, self.channels))
            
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
        """Real-time audio callback"""
        if status:
            print(f"Audio status: {status}")
        
        if not self.is_playing:
            outdata.fill(0)
            return
        
        try:
            # Smooth speed transitions
            speed_diff = self.target_speed - self.speed
            if abs(speed_diff) > self.speed_change_threshold:
                self.speed += speed_diff * self.speed_smoothing
            
            # Smooth pitch transitions
            pitch_diff = self.target_pitch_shift_factor - self.pitch_shift_factor
            if abs(pitch_diff) > 0.02:  # Small threshold for pitch changes
                self.pitch_shift_factor += pitch_diff * self.pitch_smoothing
            
            # Get audio chunk with current speed
            audio_chunk = self.interpolate_audio(
                self.current_position, frames, self.speed
            )
            
            # Apply pitch shifting
            audio_chunk = self.apply_pitch_shift(audio_chunk, self.pitch_shift_factor)
            
            # Apply volume
            audio_chunk *= self.volume
            
            # Store current audio chunk for visualization
            if len(audio_chunk) > 0:
                # Average channels for mono visualization
                if self.channels == 2:
                    mono_chunk = np.mean(audio_chunk, axis=1)
                else:
                    mono_chunk = audio_chunk[:, 0]
                self.current_audio_chunk = mono_chunk[:self.buffer_size] if len(mono_chunk) >= self.buffer_size else np.pad(mono_chunk, (0, self.buffer_size - len(mono_chunk)))
            
            # Ensure output shape matches
            if self.channels == 1:
                outdata[:, 0] = audio_chunk[:, 0]
                outdata[:, 1] = audio_chunk[:, 0]
            else:
                outdata[:] = audio_chunk
            
            # Update position
            self.current_position += frames * self.speed
            self.music_position = self.current_position / self.sample_rate
            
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
                channels=2,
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
    
    def control_volume_with_hand_distance(self, allHands):
        """Control volume based on distance between both hands"""
        hand_distance = self.get_hand_distance(allHands)
        
        if hand_distance is not None:
            # Map distance to volume
            distance_ratio = (hand_distance - self.hand_distance_min) / (self.hand_distance_max - self.hand_distance_min)
            distance_ratio = max(0.0, min(1.0, distance_ratio))
            
            target_volume = self.volume_min + (distance_ratio * (self.volume_max - self.volume_min))
            
            # Smooth volume transitions
            self.volume += (target_volume - self.volume) * self.volume_smoothing
            self.volume = max(0.0, self.volume)
    
    def control_speed_with_left_hand(self, landmarks):
        """Control speed based on left hand pinch gesture"""
        if len(landmarks) < 21:
            return
        
        pinch_ratio = self.get_pinch_distance(landmarks)
        
        # Map pinch distance to speed range
        target_speed = self.speed_min + (pinch_ratio * (self.speed_max - self.speed_min))
        
        # Smooth speed transitions
        speed_diff = target_speed - self.target_speed
        if abs(speed_diff) > self.speed_change_threshold:
            self.target_speed += speed_diff * self.speed_smoothing
    
    def update_audio_spectrum(self):
        """Update the audio spectrum for visualization"""
        if not self.is_playing or len(self.current_audio_chunk) == 0:
            # Fade out when not playing
            self.audio_spectrum *= 0.9
            return
        
        try:
            # Apply FFT to get frequency spectrum
            fft_data = fft(self.current_audio_chunk)
            magnitude = np.abs(fft_data[:len(fft_data)//2])
            
            # Group frequencies into 32 bands
            band_size = len(magnitude) // 32
            spectrum_bands = []
            
            for i in range(32):
                start_idx = i * band_size
                end_idx = (i + 1) * band_size
                if end_idx > len(magnitude):
                    end_idx = len(magnitude)
                
                # Get average magnitude for this frequency band
                band_magnitude = np.mean(magnitude[start_idx:end_idx]) if end_idx > start_idx else 0
                spectrum_bands.append(band_magnitude)
            
            # Normalize and smooth the spectrum
            spectrum_bands = np.array(spectrum_bands)
            if np.max(spectrum_bands) > 0:
                spectrum_bands = spectrum_bands / np.max(spectrum_bands)
            
            # Apply smoothing
            self.audio_spectrum = (self.spectrum_smoothing * self.audio_spectrum + 
                                 (1 - self.spectrum_smoothing) * spectrum_bands)
            
        except Exception as e:
            print(f"Error updating spectrum: {e}")

    def draw_audio_visualizer(self, img, left_center, right_center):
        """Draw audio spectrum visualizer mirrored above and below the connection line"""
        if not self.is_playing or left_center is None or right_center is None:
            return
        
        # Fixed number of bars that will ALWAYS span the full line
        bar_count = 32  # Fixed count for consistent appearance
        
        # Calculate overall audio energy for global scaling
        overall_energy = np.mean(self.audio_spectrum) if len(self.audio_spectrum) > 0 else 0.1
        overall_energy = max(0.1, overall_energy)  # Minimum energy for visibility
        
        # Get spectrum data
        if len(self.audio_spectrum) >= bar_count:
            interpolated_spectrum = self.audio_spectrum[:bar_count]
        else:
            # Interpolate to get exactly 32 values
            spectrum_indices = np.linspace(0, len(self.audio_spectrum)-1, bar_count)
            interpolated_spectrum = np.interp(spectrum_indices, np.arange(len(self.audio_spectrum)), self.audio_spectrum)
        
        # Calculate line properties
        line_length = int(math.sqrt((right_center[0] - left_center[0])**2 + (right_center[1] - left_center[1])**2))
        
        # Dynamic height based on distance and overall audio energy
        base_height = 30
        height_scale = min(2.0, max(0.8, line_length / 200.0))
        max_height = int(base_height * height_scale * (1 + overall_energy * 2))  # Scale with audio energy
        
        # Calculate the angle and perpendicular direction
        angle = math.atan2(right_center[1] - left_center[1], right_center[0] - left_center[0])
        perp_x = -math.sin(angle)
        perp_y = math.cos(angle)
        
        # Fixed bar width
        fixed_bar_width = 3
        
        # Force bars to span EXACTLY from left_center to right_center
        for i in range(bar_count):
            # Force distribution across the ENTIRE line (0.0 to 1.0)
            t = i / (bar_count - 1)  # This MUST go from 0.0 to 1.0
            
            # Calculate position EXACTLY on the line from left to right hand
            line_x = left_center[0] + t * (right_center[0] - left_center[0])
            line_y = left_center[1] + t * (right_center[1] - left_center[1])
            
            # Convert to integers
            line_x = int(line_x)
            line_y = int(line_y)
            
            # Calculate bar height with both individual frequency and overall energy scaling
            individual_energy = interpolated_spectrum[i]
            combined_energy = (individual_energy * 0.7) + (overall_energy * 0.3)  # Mix individual and global
            bar_height = max(3, int(combined_energy * max_height))  # Minimum 3px height
            
            # Color intensity based on combined energy
            intensity = max(120, min(255, int(160 + (combined_energy * 95))))
            color = (intensity, intensity, intensity)
            
            # Calculate bar endpoints (mirrored above and below)
            bar_top_x = int(line_x + perp_x * bar_height)
            bar_top_y = int(line_y + perp_y * bar_height)
            bar_bottom_x = int(line_x - perp_x * bar_height)
            bar_bottom_y = int(line_y - perp_y * bar_height)
            
            # Draw the bars
            cv2.line(img, (line_x, line_y), (bar_top_x, bar_top_y), color, fixed_bar_width, cv2.LINE_AA)
            cv2.line(img, (line_x, line_y), (bar_bottom_x, bar_bottom_y), color, fixed_bar_width, cv2.LINE_AA)
            
            # Glow effect for prominent bars
            if bar_height > max_height * 0.6:
                glow_color = (min(255, intensity + 40), min(255, intensity + 40), min(255, intensity + 40))
                cv2.line(img, (line_x, line_y), (bar_top_x, bar_top_y), glow_color, max(1, fixed_bar_width - 1), cv2.LINE_AA)
                cv2.line(img, (line_x, line_y), (bar_bottom_x, bar_bottom_y), glow_color, max(1, fixed_bar_width - 1), cv2.LINE_AA)
    
    def draw_music_bar(self, img):
        """Draw the central music progress bar - white theme"""
        height, width = img.shape[:2]
        
        # Scale elements based on window size
        scale_factor = min(width / 1280, height / 720)
        
        # Music bar dimensions - scale with window size
        bar_width = int((width - 300) * 0.8)  # Use 80% of available width
        bar_height = int(60 * scale_factor)
        bar_x = (width - bar_width) // 2
        bar_y = height // 2 - bar_height // 2
        
        # Draw background bar - white theme with anti-aliasing
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 3)
        
        # Draw progress - white fill with anti-aliasing
        if self.music_duration > 0:
            progress = self.music_position / self.music_duration
            progress = max(0.0, min(1.0, progress))
            progress_width = int(bar_width * progress)
            
            if progress_width > 0:
                cv2.rectangle(img, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (255, 255, 255), -1)
        
        # Draw time info - white text with anti-aliasing
        current_time = int(self.music_position)
        total_time = int(self.music_duration)
        time_text = f"{current_time // 60}:{current_time % 60:02d} / {total_time // 60}:{total_time % 60:02d}"
        
        font_scale = 0.8 * scale_factor
        text_size = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        text_x = bar_x + (bar_width - text_size[0]) // 2
        text_y = bar_y + bar_height + int(35 * scale_factor)
        
        cv2.putText(img, time_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    
    def control_pitch_with_right_hand(self, landmarks):
        """Control pitch shift factor based on right hand pinch gesture"""
        if len(landmarks) < 21:
            return
        
        pinch_ratio = self.get_pinch_distance(landmarks)
        
        # Map pinch distance to pitch range in Hz
        target_pitch = self.pitch_min_hz + (pinch_ratio * (self.pitch_max_hz - self.pitch_min_hz))
        
        # Convert Hz to pitch shift factor (relative to 440Hz base)
        base_frequency = 440.0
        pitch_shift_factor = target_pitch / base_frequency
        
        # Smooth pitch transitions
        pitch_diff = target_pitch - self.target_pitch_hz
        if abs(pitch_diff) > self.pitch_change_threshold:
            self.target_pitch_hz += pitch_diff * self.pitch_smoothing
            self.pitch_hz = self.target_pitch_hz
            self.target_pitch_shift_factor = self.pitch_hz / base_frequency

    def draw_control_indicators(self, img, allHands):
        """Draw minimal indicators for hand controls"""
        height, width = img.shape[:2]
        scale_factor = min(width / 1280, height / 720)
        
        # Get hand centers for distance visualization
        left_center, right_center = self.get_hand_centers(allHands)
        
        # Find individual hands for single-hand displays
        left_hand = None
        right_hand = None
        for hand in allHands:
            if hand["label"] == "Left":
                left_hand = hand
            elif hand["label"] == "Right":
                right_hand = hand
        
        # Draw distance line between hands for volume control - all white with anti-aliasing
        if left_center and right_center:
            cv2.line(img, left_center, right_center, (255, 255, 255), 6, cv2.LINE_AA)
            
            # Update and draw audio visualizer above the connection line
            self.update_audio_spectrum()
            self.draw_audio_visualizer(img, left_center, right_center)
            
            # Show control values in the middle between hands
            mid_x = (left_center[0] + right_center[0]) // 2
            mid_y = (left_center[1] + right_center[1]) // 2
            font_scale = 0.8 * scale_factor
            
            # Only display volume in the center now
            cv2.putText(img, f"Volume: {int(self.volume * 100)}%", 
                       (mid_x - int(80 * scale_factor), mid_y + int(50 * scale_factor)), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Show speed under left hand when left hand is visible
        if left_hand:
            landmarks = left_hand["landmarks"]
            if len(landmarks) >= 9:
                thumb_tip = landmarks[4]
                text_x = thumb_tip[1] - int(60 * scale_factor)
                text_y = thumb_tip[2] + int(60 * scale_factor)  # Under the hand
                font_scale = 0.8 * scale_factor
                
                cv2.putText(img, f"Speed: {self.speed:.1f}x", 
                           (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw minimal indicators for each hand
        for hand in allHands:
            handLabel = hand["label"]
            landmarks = hand["landmarks"]
            
            if len(landmarks) < 9:
                continue
            
            thumb_tip = landmarks[4]
            
            # Only show pitch below thumb for right hand
            if handLabel == "Right":
                text_x = thumb_tip[1] - int(40 * scale_factor)
                text_y = thumb_tip[2] + int(40 * scale_factor)  # Below thumb
                font_scale = 0.7 * scale_factor
                
                cv2.putText(img, f"Pitch: {int(self.pitch_hz)}Hz", 
                           (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    
    def draw_ui(self, img):
        """Draw minimal user interface"""
        height, width = img.shape[:2]
        
        # Scale UI elements based on window size
        scale_factor = min(width / 1280, height / 720)
        base_font_scale = 0.8 * scale_factor
        
        # Only show minimal status at bottom
        status_panel_x = 10
        status_panel_y = height - int(40 * scale_factor)
        status_color = (255, 255, 255)  # White color
        status_text = "PLAYING" if self.is_playing else "PAUSED"
        
        cv2.putText(img, f"Status: {status_text}", (status_panel_x, status_panel_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, base_font_scale, status_color, 2, cv2.LINE_AA)
    
    def toggle_playback(self):
        """Toggle music playback"""
        self.is_playing = not self.is_playing
        if self.is_playing:
            print("Music playing")
        else:
            print("Music paused")
    
    def run(self):
        """Main application loop"""
        # Start audio stream
        print("Starting audio stream...")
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
        
        # Set camera resolution for better quality
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Create a named window and make it resizable
        window_name = "Advanced Hand Music Controller"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1400, 900)  # Set initial large size
        
        print("\n🎵 Advanced Hand Music Controller! 🎵")
        print("=" * 60)
        print("🟢 VOLUME: Distance between both hands")
        print("🔵 SPEED: Left hand pinch (blue)")
        print("🔴 PITCH: Right hand pinch (red) - in Hz")
        print("🎼 MUSIC BAR: Central progress indicator")
        print("=" * 60)
        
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
                
                # Control volume with hand distance
                self.control_volume_with_hand_distance(allHands)
                
                # Process each detected hand
                for hand in allHands:
                    handLabel = hand["label"]
                    landmarks = hand["landmarks"]
                    
                    if handLabel == "Left":
                        self.control_speed_with_left_hand(landmarks)
                    elif handLabel == "Right":
                        self.control_pitch_with_right_hand(landmarks)
                
                # Draw control indicators
                self.draw_control_indicators(img, allHands)
                
                # Draw UI
                self.draw_ui(img)
                
                # Display
                cv2.imshow(window_name, img)
                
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
            print("Advanced controller stopped!")

def main():
    controller = AdvancedHandMusicController("music.mp3")
    controller.run()

if __name__ == "__main__":
    main()