import os
import json
import random
import time
from datetime import datetime
from config import (
    LLM_API_CONFIG, SYSTEM_PROMPTS, EMOTION_CONFIG, COMPANION_CONFIG
)

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    print("⚠ requests库未安装，大模型API功能将被禁用")


class LLMClient:
    def __init__(self, provider=None, config=None):
        self.config = config or LLM_API_CONFIG
        self.provider = provider or self.config['default_provider']
        self.providers = self.config['providers']
        
        self.api_key = ''
        self.base_url = ''
        self.model = ''
        self.max_tokens = 500
        self.temperature = 0.8
        self.timeout = 30
        
        self._load_provider_config()
        
        self.conversation_history = []
        self.max_history = 10

    def _load_provider_config(self):
        if self.provider in self.providers:
            provider_config = self.providers[self.provider]
            self.api_key = provider_config.get('api_key', '')
            self.base_url = provider_config.get('base_url', '')
            self.model = provider_config.get('model', '')
            self.max_tokens = provider_config.get('max_tokens', 500)
            self.temperature = provider_config.get('temperature', 0.8)
            self.timeout = provider_config.get('timeout', 30)

    def set_provider(self, provider):
        if provider in self.providers:
            self.provider = provider
            self._load_provider_config()
            return True
        return False

    def is_available(self):
        if not REQUESTS_AVAILABLE:
            return False
        if not self.api_key or not self.base_url:
            return False
        return True

    def _call_api(self, messages, system_prompt=None):
        if not self.is_available():
            return None, "API不可用"
        
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        
        full_messages = []
        if system_prompt:
            full_messages.append({'role': 'system', 'content': system_prompt})
        
        full_messages.extend(messages)
        
        payload = {
            'model': self.model,
            'messages': full_messages,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature
        }
        
        try:
            response = requests.post(
                f'{self.base_url}/chat/completions',
                headers=headers,
                json=payload,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                return content, None
            else:
                error_msg = f"API错误: {response.status_code} - {response.text}"
                return None, error_msg
                
        except requests.exceptions.Timeout:
            return None, "请求超时"
        except requests.exceptions.RequestException as e:
            return None, f"请求异常: {str(e)}"
        except (KeyError, IndexError) as e:
            return None, f"响应解析错误: {str(e)}"

    def chat(self, user_message, emotion_context=None, use_history=True):
        messages = []
        
        if use_history:
            messages.extend(self.conversation_history)
        
        messages.append({'role': 'user', 'content': user_message})
        
        system_prompt = self._build_system_prompt(emotion_context)
        
        response, error = self._call_api(messages, system_prompt)
        
        if response:
            if use_history:
                self.conversation_history.append({'role': 'user', 'content': user_message})
                self.conversation_history.append({'role': 'assistant', 'content': response})
                
                if len(self.conversation_history) > self.max_history * 2:
                    self.conversation_history = self.conversation_history[-self.max_history * 2:]
            
            return {
                'success': True,
                'response': response,
                'provider': self.provider,
                'model': self.model
            }
        else:
            return {
                'success': False,
                'response': self._get_fallback_response(user_message, emotion_context),
                'error': error,
                'is_fallback': True
            }

    def _build_system_prompt(self, emotion_context=None):
        base_prompt = SYSTEM_PROMPTS['default']
        
        if emotion_context:
            emotion_state = emotion_context.get('current_emotion', 'neutral')
            emotion_cn = EMOTION_CONFIG['emotion_cn'].get(emotion_state, emotion_state)
            emotion_emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion_state, '😐')
            
            trend = emotion_context.get('trend', '稳定')
            recent_summary = emotion_context.get('recent_summary', '')
            
            emotion_state_desc = f"{emotion_cn} {emotion_emoji}"
            
            base_prompt = base_prompt.replace('{emotion_state}', emotion_state_desc)
            base_prompt = base_prompt.replace('{emotion_trend}', f'近期情绪趋势: {trend}。{recent_summary}')
        else:
            base_prompt = base_prompt.replace('{emotion_state}', '平静')
            base_prompt = base_prompt.replace('{emotion_trend}', '暂无历史数据')
        
        return base_prompt

    def _get_fallback_response(self, user_message, emotion_context=None):
        emotion = 'neutral'
        if emotion_context:
            emotion = emotion_context.get('current_emotion', 'neutral')
        
        fallback_responses = {
            'happy': [
                "听起来您今天心情不错呢！继续保持这份好心情吧~ 😊",
                "真好！您的快乐让我也感到开心呢！有什么开心的事愿意分享吗？✨",
                "太棒了！快乐是会传染的，感谢您带来这份正能量！🎉"
            ],
            'sad': [
                "我在这里陪着您。有时候难过也是一种释放，愿意和我说说吗？💝",
                "感到难过是很正常的。请记住，您不是一个人，我会一直在这里。🤗",
                "允许自己难过，这是真实的。雨后总会有彩虹的，我陪着您等。🌈"
            ],
            'angry': [
                "深呼吸，慢慢吸气，缓缓呼气。愤怒是正常的，但别让它控制您。🌬️",
                "我感受到您的情绪了。有时候发泄出来会好一些，愿意和我说说发生了什么吗？",
                "暂时离开让您生气的环境，冷静一下。我陪着您。🧘"
            ],
            'fear': [
                "别害怕，我在这里陪着您。您比想象中更勇敢！💪",
                "恐惧是正常的，但很多时候我们恐惧的只是恐惧本身。深呼吸，告诉我您在担心什么？",
                "面对恐惧，它会变得越来越小。我陪着您一起面对。🌟"
            ],
            'surprise': [
                "哇，是什么让您这么惊讶呢？生活因意外而精彩！🎁",
                "惊讶也是一种情绪，享受这份新奇吧！保持好奇心，每一天都可能有惊喜！✨"
            ],
            'neutral': [
                "平静也是一种幸福。享受这份宁静，好好照顾自己。☕",
                "您看起来很平静。有什么想聊的吗？我随时在听。👂",
                "平静的心态是最好的状态。简单的生活也能带来幸福。🌸"
            ]
        }
        
        responses = fallback_responses.get(emotion, fallback_responses['neutral'])
        return random.choice(responses)

    def generate_comfort_message(self, emotion, emotion_context=None):
        if emotion == 'sad' and COMPANION_CONFIG.get('comfort_on_sad', True):
            system_prompt = SYSTEM_PROMPTS['comfort_sad']
            response, error = self._call_api(
                [{'role': 'user', 'content': '请安慰我'}],
                system_prompt
            )
            if response:
                return response
        
        elif emotion == 'angry' and COMPANION_CONFIG.get('comfort_on_angry', True):
            system_prompt = SYSTEM_PROMPTS['comfort_angry']
            response, error = self._call_api(
                [{'role': 'user', 'content': '我现在有点生气'}],
                system_prompt
            )
            if response:
                return response
        
        elif emotion == 'happy' and COMPANION_CONFIG.get('celebrate_on_happy', True):
            system_prompt = SYSTEM_PROMPTS['celebrate_happy']
            response, error = self._call_api(
                [{'role': 'user', 'content': '我今天很开心！'}],
                system_prompt
            )
            if response:
                return response
        
        return None

    def analyze_diary(self, diary_content, mood):
        system_prompt = SYSTEM_PROMPTS['diary_analysis']
        system_prompt = system_prompt.replace('{diary_content}', diary_content)
        system_prompt = system_prompt.replace('{mood}', EMOTION_CONFIG['emotion_cn'].get(mood, mood))
        
        response, error = self._call_api(
            [{'role': 'user', 'content': '请分析我的日记'}],
            system_prompt
        )
        
        if response:
            return {
                'success': True,
                'analysis': response
            }
        else:
            return {
                'success': False,
                'analysis': self._get_fallback_diary_analysis(mood),
                'is_fallback': True
            }

    def _get_fallback_diary_analysis(self, mood):
        analyses = {
            'happy': "您的日记充满了正能量！记录快乐是一种美好的习惯，继续保持这份心情吧！✨",
            'sad': "感谢您的分享。把感受写下来本身就是一种疗愈。请记住，您不是一个人。💝",
            'angry': "愤怒是真实的情绪。把它写下来有助于理解和释放。深呼吸，一切都会好起来的。🌬️",
            'fear': "把恐惧写下来是面对它的第一步。您比想象中更勇敢！💪",
            'surprise': "生活中的惊喜让每一天都充满期待！记录这些瞬间，生活会越来越精彩。🎁",
            'neutral': "平静的记录也是珍贵的。简单的生活也能带来深刻的感悟。🌸"
        }
        return analyses.get(mood, "感谢您写下今天的心情。记录本身就是一种成长。")

    def clear_history(self):
        self.conversation_history.clear()

    def get_status(self):
        return {
            'provider': self.provider,
            'model': self.model,
            'is_available': self.is_available(),
            'history_length': len(self.conversation_history)
        }


class MoodCompanion:
    def __init__(self, llm_client=None):
        self.llm = llm_client or LLMClient()
        self.emotion_history = []
        self.consecutive_sad = 0
        self.consecutive_angry = 0
        self.last_encouragement_time = 0
        self.max_consecutive_sad = COMPANION_CONFIG.get('max_consecutive_sad', 5)
        self.encouragement_interval = COMPANION_CONFIG.get('encouragement_interval', 15) * 60

    def update_emotion(self, emotion_data):
        if emotion_data is None:
            return None
        
        emotion = emotion_data['emotion']
        self.emotion_history.append({
            'emotion': emotion,
            'timestamp': datetime.now()
        })
        
        if emotion == 'sad':
            self.consecutive_sad += 1
        else:
            self.consecutive_sad = 0
        
        if emotion == 'angry':
            self.consecutive_angry += 1
        else:
            self.consecutive_angry = 0
        
        return self._check_for_intervention(emotion, emotion_data)

    def _check_for_intervention(self, emotion, emotion_data):
        interventions = []
        
        current_time = time.time()
        
        if emotion == 'sad' and self.consecutive_sad >= 3:
            comfort_msg = self.llm.generate_comfort_message('sad', self._get_emotion_context())
            if comfort_msg:
                interventions.append({
                    'type': 'comfort_sad',
                    'message': comfort_msg,
                    'priority': 'high'
                })
        
        elif emotion == 'angry' and self.consecutive_angry >= 3:
            comfort_msg = self.llm.generate_comfort_message('angry', self._get_emotion_context())
            if comfort_msg:
                interventions.append({
                    'type': 'comfort_angry',
                    'message': comfort_msg,
                    'priority': 'high'
                })
        
        elif emotion == 'happy':
            celebrate_msg = self.llm.generate_comfort_message('happy', self._get_emotion_context())
            if celebrate_msg:
                interventions.append({
                    'type': 'celebrate_happy',
                    'message': celebrate_msg,
                    'priority': 'medium'
                })
        
        if current_time - self.last_encouragement_time > self.encouragement_interval:
            from config import QUOTES_CONFIG
            quotes = QUOTES_CONFIG['by_emotion'].get(emotion, QUOTES_CONFIG['general'])
            if quotes:
                interventions.append({
                    'type': 'encouragement',
                    'message': random.choice(quotes),
                    'priority': 'low'
                })
                self.last_encouragement_time = current_time
        
        return interventions if interventions else None

    def _get_emotion_context(self):
        if not self.emotion_history:
            return None
        
        recent = self.emotion_history[-10:]
        
        counts = {}
        for record in recent:
            emo = record['emotion']
            counts[emo] = counts.get(emo, 0) + 1
        
        dominant = max(counts, key=counts.get) if counts else 'neutral'
        percentage = (counts.get(dominant, 0) / len(recent)) * 100
        
        if len(self.emotion_history) >= 10:
            first_half = self.emotion_history[-20:-10] if len(self.emotion_history) >= 20 else self.emotion_history[:len(self.emotion_history)//2]
            second_half = self.emotion_history[-10:]
            
            first_counts = {}
            for r in first_half:
                first_counts[r['emotion']] = first_counts.get(r['emotion'], 0) + 1
            
            second_counts = {}
            for r in second_half:
                second_counts[r['emotion']] = second_counts.get(r['emotion'], 0) + 1
            
            first_dominant = max(first_counts, key=first_counts.get) if first_counts else 'neutral'
            second_dominant = max(second_counts, key=second_counts.get) if second_counts else 'neutral'
            
            if first_dominant != second_dominant:
                trend = f"从{EMOTION_CONFIG['emotion_cn'].get(first_dominant, first_dominant)}转向{EMOTION_CONFIG['emotion_cn'].get(second_dominant, second_dominant)}"
            else:
                trend = '保持稳定'
        else:
            trend = '数据不足'
        
        return {
            'current_emotion': dominant,
            'confidence': percentage,
            'trend': trend,
            'recent_summary': f"最近{len(recent)}次检测中，{EMOTION_CONFIG['emotion_cn'].get(dominant, dominant)}占主导({percentage:.0f}%)"
        }

    def chat(self, message, use_emotion_context=True):
        emotion_context = None
        if use_emotion_context:
            emotion_context = self._get_emotion_context()
        
        return self.llm.chat(message, emotion_context)

    def reset(self):
        self.emotion_history.clear()
        self.consecutive_sad = 0
        self.consecutive_angry = 0
        self.llm.clear_history()
