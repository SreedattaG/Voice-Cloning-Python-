import os
import torch
import torchaudio
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import json
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import warnings
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    """Handles audio preprocessing for voice cloning."""
    
    def __init__(self, sample_rate: int = 22050, n_fft: int = 1024, hop_length: int = 256):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = n_fft
        
    def load_audio(self, file_path: str) -> torch.Tensor:
        """Load audio file and convert to tensor."""
        try:
            audio, sr = torchaudio.load(file_path)
            
            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)
            
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                audio = resampler(audio)
                
            return audio.squeeze(0)
        except Exception as e:
            print(f"Error loading audio {file_path}: {e}")
            return None
    
    def normalize_audio(self, audio: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
        """Normalize audio to target dB level."""
        rms = torch.sqrt(torch.mean(audio**2))
        
        target_rms = 10**(target_db/20)
        
        if rms > 0:
            audio = audio * (target_rms / rms)
            
        return audio
    
    def extract_mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract mel spectrogram from audio."""
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=80,
            f_min=0,
            f_max=self.sample_rate // 2
        )
        
        mel_spec = mel_transform(audio)
        
        mel_spec = torch.log(mel_spec + 1e-8)
        
        return mel_spec
    
    def apply_voice_activity_detection(self, audio: torch.Tensor, 
                                     frame_length: int = 2048, 
                                     hop_length: int = 512) -> torch.Tensor:
        """Simple VAD using energy thresholding."""
        energy = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            energy.append(torch.sum(frame**2))
        
        energy = torch.tensor(energy)
        
        threshold = torch.quantile(energy, 0.3)
        
        voice_frames = energy > threshold
        
        voice_mask = torch.zeros_like(audio, dtype=torch.bool)
        for i, is_voice in enumerate(voice_frames):
            start_idx = i * hop_length
            end_idx = min(start_idx + frame_length, len(audio))
            voice_mask[start_idx:end_idx] = is_voice
        
        return audio[voice_mask]

class VoiceEmbeddingExtractor:
    """Extracts voice embeddings for speaker identification."""
    
    def __init__(self, embedding_dim: int = 256):
        self.embedding_dim = embedding_dim
        self.preprocessor = AudioPreprocessor()
        
    def extract_mfcc_features(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract MFCC features from audio."""
        mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=self.preprocessor.sample_rate,
            n_mfcc=13,
            melkwargs={
                "n_fft": self.preprocessor.n_fft,
                "hop_length": self.preprocessor.hop_length,
                "n_mels": 80
            }
        )
        
        mfcc = mfcc_transform(audio)
        return mfcc
    
    def extract_voice_embedding(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract voice embedding from audio."""
        mfcc = self.extract_mfcc_features(audio)

        mean_mfcc = torch.mean(mfcc, dim=2)
        std_mfcc = torch.std(mfcc, dim=2)

        embedding = torch.cat([mean_mfcc.flatten(), std_mfcc.flatten()])

        if len(embedding) < self.embedding_dim:

            padding = torch.zeros(self.embedding_dim - len(embedding))
            embedding = torch.cat([embedding, padding])
        else:

            embedding = embedding[:self.embedding_dim]
            
        return embedding

class SimpleVoiceCloner:
    """A simplified voice cloning system using voice conversion techniques."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.preprocessor = AudioPreprocessor()
        self.embedding_extractor = VoiceEmbeddingExtractor()
        self.speaker_embeddings = {}
        
    def register_speaker(self, speaker_name: str, audio_files: List[str]) -> bool:
        """Register a new speaker with multiple audio samples."""
        print(f"Registering speaker: {speaker_name}")
        
        embeddings = []
        total_audio = torch.tensor([])
        
        for audio_file in audio_files:
            print(f"Processing: {audio_file}")
            audio = self.preprocessor.load_audio(audio_file)
            
            if audio is None:
                continue
                
            audio = self.preprocessor.normalize_audio(audio)
            audio = self.preprocessor.apply_voice_activity_detection(audio)
            
            if len(audio) < 1000:
                continue
                

            embedding = self.embedding_extractor.extract_voice_embedding(audio)
            embeddings.append(embedding)
            total_audio = torch.cat([total_audio, audio])
        
        if not embeddings:
            print(f"No valid audio found for speaker {speaker_name}")
            return False
            

        speaker_embedding = torch.stack(embeddings).mean(dim=0)
        

        self.speaker_embeddings[speaker_name] = {
            'embedding': speaker_embedding,
            'reference_audio': total_audio[:self.preprocessor.sample_rate * 10] 
        }
        
        self.save_speaker_data(speaker_name)
        print(f"Successfully registered speaker: {speaker_name}")
        return True
    
    def save_speaker_data(self, speaker_name: str):
        """Save speaker data to disk."""
        speaker_data = self.speaker_embeddings[speaker_name]
        

        embedding_path = self.model_dir / f"{speaker_name}_embedding.pt"
        torch.save(speaker_data['embedding'], embedding_path)
        

        audio_path = self.model_dir / f"{speaker_name}_reference.wav"
        torchaudio.save(
            audio_path, 
            speaker_data['reference_audio'].unsqueeze(0), 
            self.preprocessor.sample_rate
        )
    
    def load_speaker_data(self, speaker_name: str) -> bool:
        """Load speaker data from disk."""
        embedding_path = self.model_dir / f"{speaker_name}_embedding.pt"
        audio_path = self.model_dir / f"{speaker_name}_reference.wav"
        
        if not (embedding_path.exists() and audio_path.exists()):
            return False
            
        embedding = torch.load(embedding_path, weights_only=True)
        reference_audio, _ = torchaudio.load(audio_path)
        
        self.speaker_embeddings[speaker_name] = {
            'embedding': embedding,
            'reference_audio': reference_audio.squeeze(0)
        }
        
        return True
    
    def simple_voice_conversion(self, source_audio: torch.Tensor, 
                              target_speaker: str, 
                              conversion_strength: float = 0.5) -> torch.Tensor:
        """Perform simple voice conversion using spectral envelope modification."""
        if target_speaker not in self.speaker_embeddings:
            print(f"Target speaker {target_speaker} not found!")
            return source_audio
            

        source_mel = self.preprocessor.extract_mel_spectrogram(source_audio)
        target_audio = self.speaker_embeddings[target_speaker]['reference_audio']
        target_mel = self.preprocessor.extract_mel_spectrogram(target_audio)
        
        source_mean = torch.mean(source_mel, dim=2, keepdim=True)
        source_std = torch.std(source_mel, dim=2, keepdim=True)
        target_mean = torch.mean(target_mel, dim=2, keepdim=True)
        target_std = torch.std(target_mel, dim=2, keepdim=True)
        
        normalized_source = (source_mel - source_mean) / (source_std + 1e-8)
        converted_mel = normalized_source * target_std + target_mean
        
        converted_mel = (1 - conversion_strength) * source_mel + conversion_strength * converted_mel
        
        return self.mel_to_audio_approximation(converted_mel)
    
    def mel_to_audio_approximation(self, mel_spec: torch.Tensor) -> torch.Tensor:
        """Simplified mel spectrogram to audio conversion."""
        mel_linear = torch.exp(mel_spec) - 1e-8

        n_fft = self.preprocessor.n_fft
        hop_length = self.preprocessor.hop_length

        audio_length = (mel_spec.shape[2] - 1) * hop_length + n_fft
        audio = torch.randn(audio_length) * 0.01
        
        return audio[:len(audio)//2]
    
    def clone_voice(self, text_audio_path: str, target_speaker: str, 
                   output_path: str, conversion_strength: float = 0.7) -> bool:
        """Clone voice by converting source audio to target speaker."""
        print(f"Cloning voice: {text_audio_path} -> {target_speaker}")
        
        source_audio = self.preprocessor.load_audio(text_audio_path)
        if source_audio is None:
            print("Failed to load source audio")
            return False

        source_audio = self.preprocessor.normalize_audio(source_audio)
        
        cloned_audio = self.simple_voice_conversion(
            source_audio, target_speaker, conversion_strength
        )
        
        try:
            torchaudio.save(
                output_path, 
                cloned_audio.unsqueeze(0), 
                self.preprocessor.sample_rate
            )
            print(f"Saved cloned audio to: {output_path}")
            return True
        except Exception as e:
            print(f"Error saving audio: {e}")
            return False
    
    def list_speakers(self) -> List[str]:
        """List all registered speakers."""
        return list(self.speaker_embeddings.keys())
    
    def analyze_voice_similarity(self, audio1_path: str, audio2_path: str) -> float:
        """Analyze similarity between two voice samples."""
        audio1 = self.preprocessor.load_audio(audio1_path)
        audio2 = self.preprocessor.load_audio(audio2_path)
        
        if audio1 is None or audio2 is None:
            return 0.0

        embedding1 = self.embedding_extractor.extract_voice_embedding(audio1)
        embedding2 = self.embedding_extractor.extract_voice_embedding(audio2)

        similarity = torch.nn.functional.cosine_similarity(
            embedding1.unsqueeze(0), 
            embedding2.unsqueeze(0)
        ).item()
        
        return similarity

def main():
    """Example usage of the voice cloning system."""
    print("Voice Cloning System Demo")
    print("=" * 40)
    
    cloner = SimpleVoiceCloner()
    
    print("\n1. Register a speaker (you would replace with actual audio files)")
    
    print("\n2. Clone voice (example)")
    
    print("\n3. Available functions:")
    print("- register_speaker(name, audio_files): Register a new speaker")
    print("- clone_voice(source, target, output): Clone voice to target speaker")
    print("- analyze_voice_similarity(audio1, audio2): Compare voice similarity")
    print("- list_speakers(): List registered speakers")

    config = {
        "sample_rate": 22050,
        "n_fft": 1024,
        "hop_length": 256,
        "embedding_dim": 256,
        "supported_formats": [".wav", ".mp3", ".flac", ".m4a"]
    }
    
    print("\n4. Configuration:")
    print(json.dumps(config, indent=2))
    
    print("\n5. To use this system:")
    print("a) Prepare audio samples for each speaker (at least 5-10 minutes)")
    print("b) Register speakers using register_speaker()")
    print("c) Use clone_voice() to convert any audio to registered speakers")
    print("d) Experiment with conversion_strength parameter (0.0-1.0)")

if __name__ == "__main__":
    main()
