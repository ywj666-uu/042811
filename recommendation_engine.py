import requests
import random
import os
import json
from pathlib import Path
from config import HUGGINGFACE_CONFIG, MUSIC_RECOMMENDATION_CONFIG, QUOTES_CONFIG


class HuggingFaceClient:
    def __init__(self, config=None):
        self.config = config or HUGGINGFACE_CONFIG
        self.api_key = self.config['api_key']
        self.model = self.config['model']
        self.api_url = self.config['sentiment_api'].format(self.model)
        self.headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def analyze_sentiment(self, text):
        if not self.api_key:
            return self._fallback_sentiment_analysis(text)
        
        payload = {"inputs": text}
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                return self._process_sentiment_result(result)
            else:
                print(f"HuggingFace API error: {response.status_code} - {response.text}")
                return self._fallback_sentiment_analysis(text)
                
        except Exception as e:
            print(f"Error calling HuggingFace API: {e}")
            return self._fallback_sentiment_analysis(text)

    def _process_sentiment_result(self, result):
        if isinstance(result, list) and len(result) > 0:
            predictions = result[0]
            if isinstance(predictions, list):
                positive_score = 0
                negative_score = 0
                neutral_score = 0
                
                for pred in predictions:
                    label = pred.get('label', '').lower()
                    score = pred.get('score', 0)
                    
                    if 'positive' in label:
                        positive_score = score
                    elif 'negative' in label:
                        negative_score = score
                    elif 'neutral' in label:
                        neutral_score = score
                
                if positive_score > negative_score and positive_score > neutral_score:
                    sentiment = 'positive'
                elif negative_score > positive_score and negative_score > neutral_score:
                    sentiment = 'negative'
                else:
                    sentiment = 'neutral'
                
                return {
                    'sentiment': sentiment,
                    'scores': {
                        'positive': positive_score,
                        'negative': negative_score,
                        'neutral': neutral_score
                    },
                    'confidence': max(positive_score, negative_score, neutral_score) * 100
                }
        
        return self._fallback_sentiment_analysis("")

    def _fallback_sentiment_analysis(self, text):
        positive_words = ['快乐', '高兴', '开心', '幸福', '兴奋', '满足', '喜悦', 'happy', 'joy', 'love', 'excited', 'pleased']
        negative_words = ['悲伤', '难过', '痛苦', '愤怒', '恐惧', '担忧', '焦虑', 'sad', 'angry', 'fear', 'worried', 'anxious', 'depressed']
        
        text_lower = text.lower()
        
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            sentiment = 'positive'
            confidence = 60 + random.randint(0, 20)
        elif negative_count > positive_count:
            sentiment = 'negative'
            confidence = 60 + random.randint(0, 20)
        else:
            sentiment = 'neutral'
            confidence = 50 + random.randint(0, 20)
        
        return {
            'sentiment': sentiment,
            'scores': {
                'positive': 0.5 if sentiment == 'positive' else 0.25,
                'negative': 0.5 if sentiment == 'negative' else 0.25,
                'neutral': 0.5 if sentiment == 'neutral' else 0.25
            },
            'confidence': confidence
        }

    def generate_text(self, prompt, max_new_tokens=None):
        if not self.api_key:
            return self._fallback_text_generation(prompt)
        
        max_new_tokens = max_new_tokens or self.config['max_new_tokens']
        generation_model = self.config['text_generation_model']
        api_url = self.config['sentiment_api'].format(generation_model)
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": self.config['temperature'],
                "return_full_text": False
            }
        }
        
        try:
            response = requests.post(
                api_url,
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    generated_text = result[0].get('generated_text', '')
                    return {
                        'text': generated_text,
                        'success': True
                    }
            
            return self._fallback_text_generation(prompt)
            
        except Exception as e:
            print(f"Error generating text: {e}")
            return self._fallback_text_generation(prompt)

    def _fallback_text_generation(self, prompt):
        fallback_responses = [
            "保持积极的心态，每一天都是新的开始。",
            "记住，困难只是暂时的，坚持下去就会看到希望。",
            "你的努力终将会有回报，相信自己。",
            "今天可能不容易，但明天会更好。",
            "每一次挑战都是成长的机会。"
        ]
        
        return {
            'text': random.choice(fallback_responses),
            'success': False,
            'note': 'Using fallback response'
        }


class MusicRecommender:
    def __init__(self, config=None):
        self.config = config or MUSIC_RECOMMENDATION_CONFIG
        self.emotion_music_map = self.config['emotion_music_map']
        self.music_directory = Path(self.config['music_directory'])
        self.enable_local_music = self.config['enable_local_music']
        
        self._sample_music_database = self._create_sample_database()

    def _create_sample_database(self):
        return {
            'classical': [
                {'title': '贝多芬 - 月光奏鸣曲', 'artist': 'Ludwig van Beethoven', 'duration': '6:00'},
                {'title': '肖邦 - 夜曲', 'artist': 'Frédéric Chopin', 'duration': '4:30'},
                {'title': '德彪西 - 月光', 'artist': 'Claude Debussy', 'duration': '5:00'},
                {'title': '莫扎特 - 小夜曲', 'artist': 'Wolfgang Amadeus Mozart', 'duration': '8:00'}
            ],
            'ambient': [
                {'title': '深海之音', 'artist': 'Ambient Sounds', 'duration': '10:00'},
                {'title': '森林呼吸', 'artist': 'Nature Sounds', 'duration': '15:00'},
                {'title': '星空漫步', 'artist': 'Space Ambient', 'duration': '12:00'}
            ],
            'chill': [
                {'title': '午后时光', 'artist': 'Lounge Music', 'duration': '5:30'},
                {'title': '日落海滩', 'artist': 'Chill Vibes', 'duration': '4:45'},
                {'title': '城市夜晚', 'artist': 'Lo-fi Producer', 'duration': '3:30'}
            ],
            'jazz': [
                {'title': 'Take Five', 'artist': 'Dave Brubeck', 'duration': '5:25'},
                {'title': 'So What', 'artist': 'Miles Davis', 'duration': '9:22'},
                {'title': 'Fly Me to the Moon', 'artist': 'Frank Sinatra', 'duration': '2:30'}
            ],
            'blues': [
                {'title': 'The Thrill Is Gone', 'artist': 'B.B. King', 'duration': '5:30'},
                {'title': 'Sweet Home Chicago', 'artist': 'Robert Johnson', 'duration': '3:00'}
            ],
            'instrumental': [
                {'title': 'Canon in D', 'artist': 'Pachelbel', 'duration': '5:00'},
                {'title': 'River Flows in You', 'artist': 'Yiruma', 'duration': '3:00'},
                {'title': 'Clair de Lune', 'artist': 'Debussy', 'duration': '5:00'}
            ],
            'nature': [
                {'title': '雨声', 'artist': 'Nature Sounds', 'duration': '30:00'},
                {'title': '海浪声', 'artist': 'Ocean Sounds', 'duration': '20:00'},
                {'title': '森林鸟鸣', 'artist': 'Forest Sounds', 'duration': '15:00'}
            ],
            'pop': [
                {'title': 'Happy', 'artist': 'Pharrell Williams', 'duration': '3:53'},
                {'title': 'Can\'t Stop the Feeling', 'artist': 'Justin Timberlake', 'duration': '3:56'},
                {'title': 'Good Vibrations', 'artist': 'The Beach Boys', 'duration': '3:35'}
            ],
            'dance': [
                {'title': 'Uptown Funk', 'artist': 'Mark Ronson ft. Bruno Mars', 'duration': '4:30'},
                {'title': 'Levels', 'artist': 'Avicii', 'duration': '3:20'},
                {'title': 'Stayin\' Alive', 'artist': 'Bee Gees', 'duration': '4:45'}
            ],
            'upbeat': [
                {'title': 'Walking on Sunshine', 'artist': 'Katrina and the Waves', 'duration': '3:59'},
                {'title': 'I Wanna Dance with Somebody', 'artist': 'Whitney Houston', 'duration': '4:51'},
                {'title': 'Dancing Queen', 'artist': 'ABBA', 'duration': '3:50'}
            ],
            'piano': [
                {'title': 'Comptine d\'un autre été', 'artist': 'Yann Tiersen', 'duration': '2:20'},
                {'title': 'Gymnopedie No. 1', 'artist': 'Erik Satie', 'duration': '3:00'},
                {'title': 'Turkish March', 'artist': 'Mozart', 'duration': '3:30'}
            ],
            'melancholic': [
                {'title': 'Adagio for Strings', 'artist': 'Samuel Barber', 'duration': '8:00'},
                {'title': 'Clair de Lune', 'artist': 'Debussy', 'duration': '5:00'},
                {'title': 'Gloomy Sunday', 'artist': 'Billie Holiday', 'duration': '3:10'}
            ],
            'electronic': [
                {'title': 'Strobe', 'artist': 'deadmau5', 'duration': '10:30'},
                {'title': 'Bloom', 'artist': 'ODESZA', 'duration': '4:00'},
                {'title': 'Innerbloom', 'artist': 'RÜFÜS DU SOL', 'duration': '9:30'}
            ],
            'experimental': [
                {'title': 'Everything in Its Right Place', 'artist': 'Radiohead', 'duration': '4:11'},
                {'title': 'Paper Bag', 'artist': 'Fiona Apple', 'duration': '3:40'}
            ],
            'lo-fi': [
                {'title': 'Luv(sic)', 'artist': 'Nujabes', 'duration': '4:45'},
                {'title': 'Feather', 'artist': 'Nujabes', 'duration': '3:15'},
                {'title': 'Chill Day', 'artist': 'LAKEY INSPIRED', 'duration': '3:00'}
            ]
        }

    def recommend(self, emotion, count=3):
        genres = self.emotion_music_map.get(emotion, ['neutral'])
        
        recommendations = []
        used_titles = set()
        
        for genre in genres:
            if genre in self._sample_music_database:
                available = [m for m in self._sample_music_database[genre] if m['title'] not in used_titles]
                if available:
                    selected = random.choice(available)
                    recommendations.append({
                        **selected,
                        'genre': genre,
                        'emotion': emotion
                    })
                    used_titles.add(selected['title'])
                    
                    if len(recommendations) >= count:
                        break
        
        if len(recommendations) < count:
            all_music = []
            for genre_music in self._sample_music_database.values():
                all_music.extend([m for m in genre_music if m['title'] not in used_titles])
            
            random.shuffle(all_music)
            for music in all_music[:count - len(recommendations)]:
                recommendations.append({
                    **music,
                    'genre': 'various',
                    'emotion': emotion
                })
        
        return recommendations

    def get_local_music_files(self):
        if not self.music_directory.exists():
            return []
        
        music_extensions = ['.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac']
        music_files = []
        
        for ext in music_extensions:
            music_files.extend(list(self.music_directory.rglob(f'*{ext}')))
        
        return [str(f) for f in music_files]

    def recommend_with_local_files(self, emotion, count=3):
        recommendations = self.recommend(emotion, count)
        
        if self.enable_local_music:
            local_files = self.get_local_music_files()
            if local_files:
                random.shuffle(local_files)
                for i, file_path in enumerate(local_files[:min(2, count)]):
                    file_name = Path(file_path).stem
                    if i < len(recommendations):
                        recommendations[i]['local_file'] = file_path
                    else:
                        recommendations.append({
                            'title': file_name,
                            'artist': 'Local File',
                            'genre': 'local',
                            'emotion': emotion,
                            'local_file': file_path
                        })
        
        return recommendations


class QuoteGenerator:
    def __init__(self, config=None):
        self.config = config or QUOTES_CONFIG
        self.emotion_quotes = self.config['emotion_quotes']
        
        self._additional_quotes = {
            'angry': [
                '忍耐是痛苦的，但它的果实是甜蜜的。',
                '当你愤怒时，数到十；如果非常愤怒，数到一百。',
                '愤怒的火焰烧得越旺，最后烧焦的是自己。',
                '控制情绪，不要让情绪控制你。'
            ],
            'disgust': [
                '世界上没有绝对的美丑，只有不同的视角。',
                '学会欣赏差异，生活会更加丰富多彩。',
                '保持包容的心，接纳世间万物。'
            ],
            'fear': [
                '唯一值得恐惧的就是恐惧本身。',
                '勇气不是没有恐惧，而是在恐惧面前依然前行。',
                '每一次克服恐惧，你都会变得更强大。',
                '恐惧是想象的产物，勇敢面对它，它就会消失。',
                '走出舒适区，你会发现恐惧不过是纸老虎。'
            ],
            'happy': [
                '幸福不是目的地，而是一段旅程。',
                '分享快乐，快乐加倍；分担痛苦，痛苦减半。',
                '快乐是一种选择，每天都选择快乐。',
                '生活中的小确幸，累积成大幸福。',
                '感恩每一个美好的瞬间。'
            ],
            'sad': [
                '雨后必有彩虹，黑暗过后是黎明。',
                '允许自己悲伤，但不要沉溺其中。',
                '每一次哭泣都是一次释放，擦干眼泪继续前行。',
                '悲伤是心灵的雨季，但雨季总会过去。',
                '真正的强者在悲伤中依然能找到前进的力量。'
            ],
            'surprise': [
                '生活因未知而精彩，因惊喜而美丽。',
                '保持好奇心，每一天都可能有惊喜。',
                '意外往往是最好的安排。',
                '拥抱变化，享受生活中的每一个惊喜。'
            ],
            'neutral': [
                '平常心是道。',
                '宠辱不惊，闲看庭前花开花落。',
                '保持内心的平静，才能看清世界的真相。',
                '简单生活，快乐相随。',
                '在喧嚣中保持宁静，在忙碌中寻找平衡。'
            ]
        }

    def get_quote(self, emotion, randomize=True):
        quotes = self.emotion_quotes.get(emotion, [])
        additional = self._additional_quotes.get(emotion, [])
        
        all_quotes = quotes + additional
        
        if not all_quotes:
            all_quotes = ['保持积极的心态，每一天都是新的开始。']
        
        if randomize:
            return random.choice(all_quotes)
        else:
            return all_quotes[0]

    def get_multiple_quotes(self, emotion, count=3):
        quotes = self.emotion_quotes.get(emotion, [])
        additional = self._additional_quotes.get(emotion, [])
        
        all_quotes = quotes + additional
        
        if not all_quotes:
            all_quotes = ['保持积极的心态，每一天都是新的开始。']
        
        if len(all_quotes) <= count:
            return all_quotes
        
        return random.sample(all_quotes, count)

    def get_quote_with_context(self, emotion):
        quote = self.get_quote(emotion)
        
        context_messages = {
            'angry': '检测到您可能感到愤怒，这里有一句提醒：',
            'disgust': '检测到您可能感到厌恶，希望这句话能帮助您：',
            'fear': '检测到您可能感到恐惧，请记住：',
            'happy': '检测到您很开心！送给您一句祝福：',
            'sad': '检测到您可能感到悲伤，希望这句话能给您力量：',
            'surprise': '检测到您很惊讶！这里有一句关于惊喜的话：',
            'neutral': '检测到您心态平静，送您一句智慧箴言：'
        }
        
        context = context_messages.get(emotion, '为您推荐一句励志语录：')
        
        return {
            'context': context,
            'quote': quote,
            'emotion': emotion
        }


class RecommendationEngine:
    def __init__(self, huggingface_client=None, music_recommender=None, quote_generator=None):
        self.hf_client = huggingface_client or HuggingFaceClient()
        self.music_recommender = music_recommender or MusicRecommender()
        self.quote_generator = quote_generator or QuoteGenerator()

    def generate_personalized_recommendation(self, emotion, emotion_stats=None):
        quote = self.quote_generator.get_quote_with_context(emotion)
        
        music = self.music_recommender.recommend_with_local_files(emotion, count=3)
        
        additional_tips = self._generate_tips(emotion, emotion_stats)
        
        return {
            'emotion': emotion,
            'quote': quote,
            'music_recommendations': music,
            'tips': additional_tips,
            'generated_at': None
        }

    def _generate_tips(self, emotion, stats=None):
        tips = []
        
        emotion_tips = {
            'angry': [
                '建议：尝试深呼吸，慢慢吸气然后缓缓呼气。',
                '建议：暂时离开让您感到愤怒的环境，冷静一下。',
                '建议：可以尝试一些放松的活动，如散步或听轻音乐。'
            ],
            'disgust': [
                '建议：尝试从不同角度看待让您感到不适的事物。',
                '建议：保持开放的心态，接纳不同的观点和感受。'
            ],
            'fear': [
                '建议：识别您的恐惧来源，面对它而不是逃避。',
                '建议：从小事做起，逐步建立自信。',
                '建议：寻求支持，与信任的人分享您的感受。'
            ],
            'happy': [
                '建议：继续保持这份好心情！',
                '建议：与他人分享您的快乐，让快乐传播。',
                '建议：记录下让您开心的瞬间，以后可以回味。'
            ],
            'sad': [
                '建议：允许自己感受悲伤，不要压抑情绪。',
                '建议：与朋友或家人交流，寻求支持。',
                '建议：做一些让自己稍微舒服一点的事情，比如看喜欢的电影。',
                '建议：如果情绪持续低落，请考虑寻求专业帮助。'
            ],
            'surprise': [
                '建议：享受这个惊喜时刻！',
                '建议：保持好奇心，生活中处处有惊喜。'
            ],
            'neutral': [
                '建议：保持这份平静的心态。',
                '建议：可以尝试一些新的活动，为生活增添色彩。',
                '建议：利用平静的时刻反思和规划。'
            ]
        }
        
        tips.extend(emotion_tips.get(emotion, []))
        
        if stats and 'statistics' in stats:
            stats_dict = stats['statistics']
            for emo, data in stats_dict.items():
                if emo != emotion and data['percentage'] > 20:
                    if emo == 'sad':
                        tips.append(f'注意：您近期悲伤情绪占比{data["percentage"]:.1f}%，请关注自己的情绪健康。')
                    elif emo == 'angry':
                        tips.append(f'注意：您近期愤怒情绪占比{data["percentage"]:.1f}%，建议适当放松。')
        
        return tips

    def analyze_and_recommend(self, text_input=None, emotion_data=None):
        if text_input:
            sentiment_analysis = self.hf_client.analyze_sentiment(text_input)
        else:
            sentiment_analysis = None
        
        if emotion_data:
            emotion = emotion_data.get('emotion', 'neutral')
        elif sentiment_analysis:
            sentiment = sentiment_analysis['sentiment']
            if sentiment == 'positive':
                emotion = 'happy'
            elif sentiment == 'negative':
                emotion = 'sad'
            else:
                emotion = 'neutral'
        else:
            emotion = 'neutral'
        
        recommendation = self.generate_personalized_recommendation(emotion)
        
        return {
            'sentiment_analysis': sentiment_analysis,
            'emotion_based_recommendation': recommendation
        }
