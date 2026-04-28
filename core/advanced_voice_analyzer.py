import numpy as np
import random
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class MelSpectrogramExtractor:
    def __init__(self, sampling_rate=16000, n_fft=512, hop_length=256, n_mels=128):
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
        self.librosa_available = False
        self._check_librosa()
        
        self.mel_filterbank = None
        self._init_mel_filterbank()
    
    def _check_librosa(self):
        try:
            import librosa
            self.librosa_available = True
            self.librosa = librosa
        except ImportError:
            self.librosa_available = False
    
    def _init_mel_filterbank(self):
        if self.librosa_available:
            return
        
        f_min = 0.0
        f_max = self.sampling_rate / 2
        
        mel_min = self._hz_to_mel(f_min)
        mel_max = self._hz_to_mel(f_max)
        
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = self._mel_to_hz(mel_points)
        
        bin = np.floor((self.n_fft + 1) * hz_points / self.sampling_rate)
        
        self.mel_filterbank = np.zeros((self.n_mels, int(self.n_fft / 2 + 1)))
        
        for m in range(1, self.n_mels + 1):
            f_m_minus = int(bin[m - 1])
            f_m = int(bin[m])
            f_m_plus = int(bin[m + 1])
            
            for k in range(f_m_minus, f_m):
                self.mel_filterbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
            for k in range(f_m, f_m_plus):
                self.mel_filterbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])
    
    def _hz_to_mel(self, hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    
    def _mel_to_hz(self, mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    
    def extract_melspectrogram(self, audio_data, sampling_rate=None):
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        
        if self.librosa_available:
            try:
                melspec = self.librosa.feature.melspectrogram(
                    y=audio_data,
                    sr=sampling_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    n_mels=self.n_mels
                )
                melspec_db = self.librosa.power_to_db(melspec, ref=np.max)
                return melspec_db
            except Exception as e:
                print(f"Librosa提取失败: {e}，使用备用方法")
        
        return self._extract_melspec_fallback(audio_data, sampling_rate)
    
    def _extract_melspec_fallback(self, audio_data, sampling_rate):
        if len(audio_data) < self.n_fft:
            pad_length = self.n_fft - len(audio_data)
            audio_data = np.pad(audio_data, (0, pad_length), 'constant')
        
        n_frames = (len(audio_data) - self.n_fft) // self.hop_length + 1
        melspec = np.zeros((self.n_mels, n_frames))
        
        for i in range(n_frames):
            start = i * self.hop_length
            end = start + self.n_fft
            frame = audio_data[start:end]
            
            window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft)
            frame_windowed = frame * window
            
            fft = np.fft.rfft(frame_windowed)
            power = np.abs(fft) ** 2
            
            mel_energy = np.dot(self.mel_filterbank, power)
            
            melspec[:, i] = mel_energy
        
        melspec_db = 10 * np.log10(melspec + 1e-10)
        melspec_db = melspec_db - np.max(melspec_db)
        
        return melspec_db
    
    def extract_mfcc(self, melspectrogram, n_mfcc=13):
        if self.librosa_available:
            try:
                mfcc = self.librosa.feature.mfcc(S=melspectrogram, n_mfcc=n_mfcc)
                return mfcc
            except:
                pass
        
        return self._dct(melspectrogram)[:n_mfcc]
    
    def _dct(self, matrix):
        n_frames, n_mels = matrix.shape[1], matrix.shape[0]
        result = np.zeros((n_mels, n_frames))
        
        for k in range(n_mels):
            for n in range(n_frames):
                sum_val = 0.0
                for m in range(n_mels):
                    sum_val += matrix[m, n] * np.cos(np.pi * k * (2 * m + 1) / (2 * n_mels))
                result[k, n] = sum_val * np.sqrt(2.0 / n_mels)
        
        return result
    
    def extract_features(self, audio_data, sampling_rate=None):
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        
        if len(audio_data) == 0:
            return None
        
        melspec = self.extract_melspectrogram(audio_data, sampling_rate)
        
        mfcc = self.extract_mfcc(melspec)
        
        features = {
            'melspectrogram': melspec,
            'mfcc': mfcc,
            'melspec_mean': np.mean(melspec, axis=1),
            'melspec_std': np.std(melspec, axis=1),
            'mfcc_mean': np.mean(mfcc, axis=1),
            'mfcc_std': np.std(mfcc, axis=1),
            'melspec_flatten': melspec.flatten(),
            'mfcc_flatten': mfcc.flatten()
        }
        
        return features


class LightweightSERModel:
    def __init__(self, use_torch=True, use_tf=True):
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.torch_available = False
        self.tf_available = False
        self.model_loaded = False
        self.model_type = None
        self.model = None
        
        self._check_backends(use_torch, use_tf)
    
    def _check_backends(self, use_torch, use_tf):
        if use_torch:
            try:
                import torch
                self.torch_available = True
                self.torch = torch
            except ImportError:
                pass
        
        if use_tf and not self.torch_available:
            try:
                import tensorflow as tf
                self.tf_available = True
                self.tf = tf
            except ImportError:
                pass
        
        self._build_fallback_model()
    
    def _build_fallback_model(self):
        self.model = SERFallbackModel(emotions=self.emotions)
        self.model_type = 'fallback'
        self.model_loaded = True
    
    def load_model(self, model_path=None, backend='auto'):
        if backend == 'auto' or backend == 'torch':
            if self.torch_available:
                return self._load_torch_model(model_path)
        
        if backend == 'auto' or backend == 'tensorflow':
            if self.tf_available:
                return self._load_tf_model(model_path)
        
        print("未找到深度学习后端，使用备用模型")
        return True
    
    def _load_torch_model(self, model_path):
        try:
            model_path = model_path or Path(__file__).parent.parent / 'models' / 'ser_model.pt'
            
            if Path(model_path).exists():
                self.model = self.torch.load(model_path)
                self.model.eval()
                self.model_type = 'torch'
                self.model_loaded = True
                print(f"✓ PyTorch模型加载成功: {model_path}")
                return True
            else:
                print(f"⚠ 模型文件不存在: {model_path}，使用备用模型")
                return True
        except Exception as e:
            print(f"⚠ PyTorch模型加载失败: {e}，使用备用模型")
            return True
    
    def _load_tf_model(self, model_path):
        try:
            model_path = model_path or Path(__file__).parent.parent / 'models' / 'ser_model.h5'
            
            if Path(model_path).exists():
                self.model = self.tf.keras.models.load_model(model_path)
                self.model_type = 'tensorflow'
                self.model_loaded = True
                print(f"✓ TensorFlow模型加载成功: {model_path}")
                return True
            else:
                print(f"⚠ 模型文件不存在: {model_path}，使用备用模型")
                return True
        except Exception as e:
            print(f"⚠ TensorFlow模型加载失败: {e}，使用备用模型")
            return True
    
    def predict(self, features):
        if features is None:
            return self._random_prediction()
        
        if self.model_type == 'torch':
            return self._predict_torch(features)
        elif self.model_type == 'tensorflow':
            return self._predict_tf(features)
        else:
            return self.model.predict(features)
    
    def _predict_torch(self, features):
        try:
            with self.torch.no_grad():
                input_tensor = self._prepare_input_torch(features)
                output = self.model(input_tensor)
                probs = self.torch.nn.functional.softmax(output, dim=1)
                
                predictions = {}
                for i, emo in enumerate(self.emotions):
                    predictions[emo] = float(probs[0, i] * 100)
                
                dominant_idx = int(probs.argmax(dim=1)[0])
                dominant_emotion = self.emotions[dominant_idx]
                
                return {
                    'emotion': dominant_emotion,
                    'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
                    'confidence': float(probs[0, dominant_idx] * 100),
                    'predictions': predictions,
                    'model_type': 'torch'
                }
        except Exception as e:
            print(f"PyTorch预测失败: {e}")
            return self._random_prediction()
    
    def _predict_tf(self, features):
        try:
            input_tensor = self._prepare_input_tf(features)
            output = self.model.predict(input_tensor, verbose=0)
            probs = output[0]
            
            predictions = {}
            for i, emo in enumerate(self.emotions):
                predictions[emo] = float(probs[i] * 100)
            
            dominant_idx = int(probs.argmax())
            dominant_emotion = self.emotions[dominant_idx]
            
            return {
                'emotion': dominant_emotion,
                'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
                'confidence': float(probs[dominant_idx] * 100),
                'predictions': predictions,
                'model_type': 'tensorflow'
            }
        except Exception as e:
            print(f"TensorFlow预测失败: {e}")
            return self._random_prediction()
    
    def _prepare_input_torch(self, features):
        mfcc = features.get('mfcc')
        if mfcc is not None:
            input_data = mfcc[np.newaxis, np.newaxis, :, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        melspec = features.get('melspectrogram')
        if melspec is not None:
            input_data = melspec[np.newaxis, np.newaxis, :, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        mfcc_mean = features.get('mfcc_mean')
        if mfcc_mean is not None:
            input_data = mfcc_mean[np.newaxis, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        return self.torch.randn(1, 1, 13, 100, dtype=self.torch.float32)
    
    def _prepare_input_tf(self, features):
        mfcc = features.get('mfcc')
        if mfcc is not None:
            return mfcc[np.newaxis, :, :, np.newaxis].astype(np.float32)
        
        melspec = features.get('melspectrogram')
        if melspec is not None:
            return melspec[np.newaxis, :, :, np.newaxis].astype(np.float32)
        
        mfcc_mean = features.get('mfcc_mean')
        if mfcc_mean is not None:
            return mfcc_mean[np.newaxis, :].astype(np.float32)
        
        return np.random.randn(1, 13, 100, 1).astype(np.float32)
    
    def _random_prediction(self):
        predictions = {e: random.uniform(5, 30) for e in self.emotions}
        dominant_emotion = random.choice(self.emotions)
        predictions[dominant_emotion] = random.uniform(50, 85)
        
        total = sum(predictions.values())
        for e in self.emotions:
            predictions[e] = (predictions[e] / total) * 100
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': predictions[dominant_emotion],
            'predictions': predictions,
            'model_type': 'fallback_random'
        }


class SERFallbackModel:
    def __init__(self, emotions):
        self.emotions = emotions
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.voice_feature_rules = {
            'mfcc_energy_variation': {
                'high': {'emotions': ['happy', 'surprise', 'angry'], 'weight': 1.3},
                'medium': {'emotions': ['neutral'], 'weight': 1.0},
                'low': {'emotions': ['sad', 'fear'], 'weight': 0.7}
            },
            'pitch_variation': {
                'high': {'emotions': ['happy', 'surprise'], 'weight': 1.4},
                'medium': {'emotions': ['neutral', 'angry'], 'weight': 1.0},
                'low': {'emotions': ['sad', 'fear'], 'weight': 0.6}
            },
            'speech_rate': {
                'fast': {'emotions': ['happy', 'angry', 'fear'], 'weight': 1.3},
                'normal': {'emotions': ['neutral', 'surprise'], 'weight': 1.0},
                'slow': {'emotions': ['sad'], 'weight': 0.7}
            },
            'pause_frequency': {
                'high': {'emotions': ['sad', 'fear', 'hesitant'], 'weight': 1.4},
                'medium': {'emotions': ['neutral'], 'weight': 1.0},
                'low': {'emotions': ['happy', 'angry'], 'weight': 1.2}
            }
        }
    
    def predict(self, features):
        predictions = {e: 0.0 for e in self.emotions}
        
        mfcc_mean = features.get('mfcc_mean', np.zeros(13))
        mfcc_std = features.get('mfcc_std', np.zeros(13))
        melspec_mean = features.get('melspec_mean', np.zeros(128))
        
        energy_variation = np.mean(mfcc_std) if len(mfcc_std) > 0 else 5.0
        if energy_variation > 10:
            energy_level = 'high'
        elif energy_variation > 5:
            energy_level = 'medium'
        else:
            energy_level = 'low'
        
        rule = self.voice_feature_rules['mfcc_energy_variation'][energy_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 15 * rule['weight']
        
        pitch_variation = np.std(melspec_mean) if len(melspec_mean) > 0 else 3.0
        if pitch_variation > 5:
            pitch_level = 'high'
        elif pitch_variation > 2:
            pitch_level = 'medium'
        else:
            pitch_level = 'low'
        
        rule = self.voice_feature_rules['pitch_variation'][pitch_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 12 * rule['weight']
        
        mfcc_delta = np.abs(np.diff(mfcc_mean)) if len(mfcc_mean) > 1 else np.zeros(12)
        avg_delta = np.mean(mfcc_delta)
        
        if avg_delta > 3:
            rate_level = 'fast'
        elif avg_delta > 1.5:
            rate_level = 'normal'
        else:
            rate_level = 'slow'
        
        rule = self.voice_feature_rules['speech_rate'][rate_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 10 * rule['weight']
        
        base_scores = {
            'neutral': 25,
            'happy': 15,
            'sad': 10,
            'angry': 10,
            'fear': 10,
            'surprise': 10
        }
        
        for e, score in base_scores.items():
            predictions[e] += score
        
        noise = {e: random.uniform(-3, 3) for e in self.emotions}
        for e in self.emotions:
            predictions[e] = max(0, predictions[e] + noise[e])
        
        total = sum(predictions.values())
        if total > 0:
            for e in self.emotions:
                predictions[e] = (predictions[e] / total) * 100
        
        dominant_emotion = max(predictions, key=predictions.get)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': predictions[dominant_emotion],
            'predictions': predictions,
            'model_type': 'fallback_rules',
            'features_used': {
                'energy_level': energy_level,
                'pitch_level': pitch_level,
                'rate_level': rate_level
            }
        }


class AdvancedVoiceAnalyzer:
    def __init__(self, use_deep_learning=True):
        self.mel_extractor = MelSpectrogramExtractor()
        self.ser_model = LightweightSERModel()
        
        self.use_deep_learning = use_deep_learning
        if use_deep_learning:
            self.ser_model.load_model()
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.history = deque(maxlen=10)
    
    def analyze_audio(self, audio_data, sampling_rate=16000):
        if audio_data is None or len(audio_data) == 0:
            return self._empty_result()
        
        audio_data = np.asarray(audio_data, dtype=np.float32)
        
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        features = self.mel_extractor.extract_features(audio_data, sampling_rate)
        
        if features is None:
            return self._empty_result()
        
        model_result = self.ser_model.predict(features)
        
        basic_features = self._extract_basic_features(audio_data, sampling_rate)
        
        result = {
            **model_result,
            'basic_features': basic_features,
            'deep_features': {
                'melspec_shape': features['melspectrogram'].shape if features.get('melspectrogram') is not None else None,
                'mfcc_shape': features['mfcc'].shape if features.get('mfcc') is not None else None,
                'model_type': model_result.get('model_type')
            },
            'timestamp': datetime.now(),
            'audio_duration': len(audio_data) / sampling_rate
        }
        
        self.history.append(result)
        
        return result
    
    def _extract_basic_features(self, audio_data, sampling_rate):
        duration = len(audio_data) / sampling_rate
        
        energy = np.sqrt(np.mean(audio_data ** 2))
        energy_std = np.std(audio_data)
        
        zero_crossings = np.sum(np.abs(np.diff(np.signbit(audio_data))))
        zcr = zero_crossings / len(audio_data)
        
        try:
            fft = np.fft.rfft(audio_data)
            freqs = np.fft.rfftfreq(len(audio_data), 1/sampling_rate)
            
            voice_mask = (freqs >= 80) & (freqs <= 255)
            if np.any(voice_mask):
                dominant_freq = freqs[voice_mask][np.argmax(np.abs(fft[voice_mask]))]
            else:
                dominant_freq = 150.0
            
            pitch_std = np.std(np.abs(fft[voice_mask])) if np.any(voice_mask) else 10.0
        except:
            dominant_freq = 150.0
            pitch_std = 10.0
        
        if dominant_freq > 200:
            pitch_category = 'high'
        elif dominant_freq > 140:
            pitch_category = 'normal'
        else:
            pitch_category = 'low'
        
        if energy_std > 0.3:
            variation_category = 'high'
        elif energy_std > 0.15:
            variation_category = 'medium'
        else:
            variation_category = 'low'
        
        return {
            'duration_seconds': duration,
            'rms_energy': float(energy),
            'energy_std': float(energy_std),
            'zero_crossing_rate': float(zcr),
            'dominant_frequency_hz': float(dominant_freq),
            'pitch_std': float(pitch_std),
            'pitch_category': pitch_category,
            'energy_variation_category': variation_category,
            'sampling_rate': sampling_rate,
            'num_samples': len(audio_data)
        }
    
    def _empty_result(self):
        predictions = {e: 0.0 for e in self.emotions}
        predictions['neutral'] = 100.0
        
        return {
            'emotion': 'neutral',
            'emotion_cn': self.emotion_cn.get('neutral', 'neutral'),
            'confidence': 100.0,
            'predictions': predictions,
            'model_type': 'empty',
            'basic_features': {},
            'deep_features': {},
            'timestamp': datetime.now(),
            'audio_duration': 0
        }
    
    def get_history(self):
        return list(self.history)
    
    def get_smoothed_prediction(self, window=3):
        if len(self.history) == 0:
            return self._empty_result()
        
        recent = list(self.history)[-min(window, len(self.history)):]
        
        avg_predictions = {e: 0.0 for e in self.emotions}
        
        weights = np.linspace(0.5, 1.0, len(recent))
        weights = weights / weights.sum()
        
        for i, record in enumerate(recent):
            pred = record.get('predictions', {})
            for e in self.emotions:
                avg_predictions[e] += pred.get(e, 0) * weights[i]
        
        dominant_emotion = max(avg_predictions, key=avg_predictions.get)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': avg_predictions[dominant_emotion],
            'predictions': avg_predictions,
            'smoothed': True,
            'window_size': len(recent)
        }
