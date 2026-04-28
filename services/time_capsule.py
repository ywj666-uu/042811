import json
import random
from datetime import datetime, date, timedelta
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class ChangchunCityContext:
    def __init__(self):
        self.city_events_2025 = {
            'spring': [
                {'date': '2025-03-15', 'event': '长春地铁6号线一期通车试运行', 'impact': 'positive', 'description': '城市交通更加便捷'},
                {'date': '2025-04-01', 'event': '长春新区智能产业园开园', 'impact': 'positive', 'description': '科技创新发展'},
                {'date': '2025-04-20', 'event': '净月潭徒步大会', 'impact': 'positive', 'description': '全民健身活动'},
            ],
            'summer': [
                {'date': '2025-06-10', 'event': '长春消夏艺术节开幕', 'impact': 'positive', 'description': '文化艺术盛宴'},
                {'date': '2025-07-01', 'event': '伪满皇宫博物院扩建开放', 'impact': 'neutral', 'description': '历史文化传承'},
                {'date': '2025-08-15', 'event': '长春国际汽车博览会', 'impact': 'positive', 'description': '汽车城盛会'},
            ],
            'autumn': [
                {'date': '2025-09-10', 'event': '长春电影节', 'impact': 'positive', 'description': '光影艺术盛典'},
                {'date': '2025-10-01', 'event': '南湖公园菊花展', 'impact': 'positive', 'description': '秋日美景'},
                {'date': '2025-11-05', 'event': '长春首场降雪', 'impact': 'neutral', 'description': '冬日来临'},
            ],
            'winter': [
                {'date': '2025-12-01', 'event': '净月潭冰雪节开幕', 'impact': 'positive', 'description': '冰雪旅游盛宴'},
                {'date': '2025-12-25', 'event': '新天地购物中心圣诞活动', 'impact': 'positive', 'description': '节日氛围'},
            ]
        }
        
        self.city_events_2026 = {
            'spring': [
                {'date': '2026-03-20', 'event': '长春地铁7号线正式通车', 'impact': 'positive', 'description': '城市轨道交通网络完善', 'milestone': True},
                {'date': '2026-04-05', 'event': '东部快速路南延工程竣工', 'impact': 'positive', 'description': '城市交通更顺畅', 'milestone': True},
                {'date': '2026-04-25', 'event': '长春南站综合交通枢纽启用', 'impact': 'positive', 'description': '立体化交通体系建成', 'milestone': True},
                {'date': '2026-05-01', 'event': '中央商务区CBD核心区落成', 'impact': 'positive', 'description': '城市新地标崛起', 'milestone': True},
                {'date': '2026-05-15', 'event': '长春国家区域创新中心揭牌', 'impact': 'positive', 'description': '科技创新能级跃升', 'milestone': True},
            ],
            'summer': [
                {'date': '2026-06-01', 'event': '南溪湿地公园二期开放', 'impact': 'positive', 'description': '生态宜居城市建设'},
                {'date': '2026-07-10', 'event': '长春国际会展中心新馆启用', 'impact': 'positive', 'description': '会展业升级'},
            ],
            'autumn': [
                {'date': '2026-09-01', 'event': '东北亚博览中心扩建完成', 'impact': 'positive', 'description': '对外开放新平台'},
            ],
            'winter': [
                {'date': '2026-12-01', 'event': '长春冰雪大世界新园区开放', 'impact': 'positive', 'description': '冰雪经济升级'},
            ]
        }
        
        self.changchun_milestones_2026 = [
            {
                'quarter': 'Q1',
                'milestone': '地铁7号线通车',
                'impact': '城市通勤时间缩短30%',
                'emotion_connection': '上班族压力减轻，心情更愉悦'
            },
            {
                'quarter': 'Q1',
                'milestone': 'CBD核心区落成',
                'impact': '城市面貌焕然一新',
                'emotion_connection': '城市自豪感提升，积极情绪增加'
            },
            {
                'quarter': 'Q2',
                'milestone': '创新中心揭牌',
                'impact': '吸引更多人才和企业',
                'emotion_connection': '就业机会增加，焦虑感降低'
            },
            {
                'quarter': 'Q2',
                'milestone': '交通枢纽启用',
                'impact': '出行更加便捷',
                'emotion_connection': '日常出行更顺畅，烦躁情绪减少'
            }
        ]
    
    def get_events_for_date(self, target_date):
        year = target_date.year
        month = target_date.month
        
        if 3 <= month <= 5:
            season = 'spring'
        elif 6 <= month <= 8:
            season = 'summer'
        elif 9 <= month <= 11:
            season = 'autumn'
        else:
            season = 'winter'
        
        events_2025 = self.city_events_2025.get(season, [])
        events_2026 = self.city_events_2026.get(season, [])
        
        return {
            '2025': events_2025,
            '2026': events_2026,
            'season': season
        }
    
    def get_city_growth_context(self, compare_date):
        date_str = compare_date.strftime('%Y-%m-%d')
        
        milestones_2026 = [
            m for m in self.changchun_milestones_2026
            if compare_date >= datetime(2026, 1, 1)
        ]
        
        return {
            'year': compare_date.year,
            'has_milestones': len(milestones_2026) > 0,
            'milestones': milestones_2026,
            'city_development_stage': '快速发展期' if compare_date.year >= 2026 else '稳步建设期',
            'context_description': self._generate_context_description(compare_date)
        }
    
    def _generate_context_description(self, target_date):
        year = target_date.year
        
        if year < 2026:
            return '2025年是长春稳步发展的一年，城市基础设施建设有序推进，市民生活水平持续改善。'
        else:
            return '2026年是长春城市发展的里程碑之年！地铁7号线通车、CBD核心区落成、创新中心揭牌等重大项目相继完成，城市面貌焕然一新，市民的幸福感和获得感显著提升。'


class TimeCapsuleManager:
    def __init__(self, database_manager=None):
        self.db = database_manager
        self.city_context = ChangchunCityContext()
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        self.emotion_colors = EMOTION_CONFIG['emotion_colors']
    
    def create_snapshot(self, user_id, emotion_data, diary_content=None, tags=None):
        snapshot = {
            'user_id': user_id,
            'timestamp': datetime.now(),
            'date': date.today().isoformat(),
            'emotion': emotion_data.get('emotion', 'neutral'),
            'emotion_cn': emotion_data.get('emotion_cn', '平静'),
            'emotion_emoji': emotion_data.get('emotion_emoji', '😐'),
            'confidence': emotion_data.get('confidence', 0.0),
            'predictions': emotion_data.get('predictions', {}),
            'diary_content': diary_content,
            'tags': tags or [],
            'city_events': self._get_today_city_events()
        }
        
        if self.db:
            self._save_to_database(snapshot)
        
        return snapshot
    
    def _get_today_city_events(self):
        today = date.today()
        return self.city_context.get_events_for_date(today)
    
    def _save_to_database(self, snapshot):
        if self.db is None:
            return None
        
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO time_capsules 
                    (user_id, date, emotion, confidence, predictions, diary_content, tags, city_events_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    snapshot['user_id'],
                    snapshot['date'],
                    snapshot['emotion'],
                    snapshot['confidence'],
                    json.dumps(snapshot['predictions']),
                    snapshot['diary_content'],
                    json.dumps(snapshot['tags']),
                    json.dumps(snapshot['city_events'])
                ))
                
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            print(f"保存时光胶囊失败: {e}")
            return None
    
    def get_snapshot_by_date(self, user_id, target_date):
        if self.db:
            return self._get_from_database(user_id, target_date)
        
        return self._generate_mock_snapshot(user_id, target_date)
    
    def _get_from_database(self, user_id, target_date):
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT * FROM time_capsules 
                    WHERE user_id = ? AND date = ?
                    ORDER BY timestamp DESC LIMIT 1
                ''', (user_id, target_date.isoformat()))
                
                row = cursor.fetchone()
                
                if row:
                    return self._row_to_snapshot(row)
        except Exception as e:
            print(f"查询时光胶囊失败: {e}")
        
        return None
    
    def _row_to_snapshot(self, row):
        return {
            'user_id': row['user_id'],
            'date': row['date'],
            'emotion': row['emotion'],
            'confidence': row['confidence'],
            'predictions': json.loads(row['predictions']) if row['predictions'] else {},
            'diary_content': row['diary_content'],
            'tags': json.loads(row['tags']) if row['tags'] else [],
            'city_events': json.loads(row['city_events_json']) if row['city_events_json'] else {}
        }
    
    def _generate_mock_snapshot(self, user_id, target_date):
        year = target_date.year
        month = target_date.month
        day = target_date.day
        
        seed = (year * 10000 + month * 100 + day + user_id) % 1000
        random.seed(seed)
        
        if year < 2026:
            if month in [3, 4, 5]:
                emotions = ['neutral', 'happy', 'neutral', 'sad']
            elif month in [6, 7, 8]:
                emotions = ['happy', 'neutral', 'happy', 'neutral']
            elif month in [9, 10, 11]:
                emotions = ['neutral', 'happy', 'neutral', 'sad']
            else:
                emotions = ['neutral', 'sad', 'neutral', 'neutral']
        else:
            emotions = ['happy', 'neutral', 'happy', 'neutral', 'happy']
        
        emotion = random.choice(emotions)
        confidence = random.uniform(65, 90)
        
        diaries_2025 = {
            'spring': [
                '今天长春的春天虽然还有点冷，但阳光很好。去净月潭走了走，心情平静了很多。',
                '倒春寒又来了，外面阴冷阴冷的。工作也有点不顺，感觉压力有点大。',
                '地铁6号线试运行了，上班路上节省了10分钟！城市发展真快。',
            ],
            'summer': [
                '消夏艺术节真热闹！和朋友一起去了，表演很精彩。',
                '车博会人好多啊，看到了很多新款车。作为长春人还是挺自豪的。',
                '夏天的长春真舒服，不那么热。晚上去南湖散步很惬意。',
            ],
            'autumn': [
                '电影节来了！今年的片子质量很高，看了好几部。',
                '南湖的菊花展很美，但秋风也带来了一丝凉意。',
                '第一场雪来了，有点突然，但雪景真的很美。',
            ],
            'winter': [
                '冰雪节开幕了，今年的冰雕比去年还要好看！',
                '圣诞氛围很浓，新天地人很多。和家人一起吃了火锅。',
            ]
        }
        
        diaries_2026 = {
            'spring': [
                '地铁7号线通车了！这是长春发展的里程碑。上班再也不用挤公交了，心情特别好。',
                'CBD核心区落成，城市面貌焕然一新。作为长春人，真的感到很骄傲！',
                '创新中心揭牌了，长春正在成为科技创新之城。未来充满希望。',
                '交通枢纽启用了，去机场和火车站都更方便了。出行体验大大提升！',
                '春天的长春充满了希望，城市发展的速度超出想象。每一天都能感受到变化。',
            ],
            'summer': [
                '南溪湿地公园二期开放了，周末去散步很舒服。生态环境越来越好。',
                '今年的夏天特别惬意，城市的变化让生活更美好了。',
            ]
        }
        
        if 3 <= month <= 5:
            season = 'spring'
        elif 6 <= month <= 8:
            season = 'summer'
        elif 9 <= month <= 11:
            season = 'autumn'
        else:
            season = 'winter'
        
        diaries = diaries_2026 if year >= 2026 else diaries_2025
        diary_content = random.choice(diaries.get(season, diaries['spring']))
        
        predictions = {e: random.uniform(5, 30) for e in self.emotions}
        predictions[emotion] = confidence
        
        city_events = self.city_context.get_events_for_date(target_date)
        
        return {
            'user_id': user_id,
            'date': target_date.isoformat(),
            'emotion': emotion,
            'emotion_cn': self.emotion_cn.get(emotion, emotion),
            'emotion_emoji': self.emotion_emojis.get(emotion, '😐'),
            'confidence': confidence,
            'predictions': predictions,
            'diary_content': diary_content,
            'tags': ['auto_generated'],
            'city_events': city_events,
            'is_mock': True
        }
    
    def compare_last_year(self, user_id, current_snapshot=None):
        today = date.today()
        
        try:
            last_year_date = today.replace(year=today.year - 1)
        except ValueError:
            last_year_date = today.replace(year=today.year - 1, day=28)
        
        current_data = current_snapshot or self.get_snapshot_by_date(user_id, today)
        last_year_data = self.get_snapshot_by_date(user_id, last_year_date)
        
        city_context_2026 = self.city_context.get_city_growth_context(today)
        
        comparison = {
            'comparison_date': today.isoformat(),
            'last_year_date': last_year_date.isoformat(),
            'current': current_data,
            'last_year': last_year_data,
            'city_context': city_context_2026,
            'emotion_diff': self._calculate_emotion_difference(current_data, last_year_data),
            'growth_analysis': self._analyze_growth(current_data, last_year_data, city_context_2026)
        }
        
        return comparison
    
    def _calculate_emotion_difference(self, current, last_year):
        if current is None or last_year is None:
            return None
        
        current_emotion = current.get('emotion', 'neutral')
        last_emotion = last_year.get('emotion', 'neutral')
        
        emotion_values = {
            'happy': 2,
            'surprise': 1,
            'neutral': 0,
            'fear': -1,
            'sad': -2,
            'angry': -2
        }
        
        current_value = emotion_values.get(current_emotion, 0)
        last_value = emotion_values.get(last_emotion, 0)
        
        difference = current_value - last_value
        
        if difference > 0:
            trend = 'improving'
            trend_cn = '情绪提升'
        elif difference < 0:
            trend = 'declining'
            trend_cn = '情绪下降'
        else:
            if current_emotion == last_emotion:
                trend = 'stable'
                trend_cn = '情绪稳定'
            else:
                trend = 'same_level'
                trend_cn = '情绪持平'
        
        return {
            'current_emotion': current_emotion,
            'current_emotion_cn': current.get('emotion_cn', current_emotion),
            'current_emoji': current.get('emotion_emoji', '😐'),
            'last_year_emotion': last_emotion,
            'last_year_emotion_cn': last_year.get('emotion_cn', last_emotion),
            'last_year_emoji': last_year.get('emotion_emoji', '😐'),
            'difference_value': difference,
            'trend': trend,
            'trend_cn': trend_cn,
            'is_positive': difference >= 0
        }
    
    def _analyze_growth(self, current, last_year, city_context):
        analysis = {
            'emotional_growth': None,
            'city_connection': None,
            'recommendations': []
        }
        
        if current is None or last_year is None:
            return analysis
        
        diff = self._calculate_emotion_difference(current, last_year)
        year = datetime.now().year
        
        emotional_analysis = self._generate_emotional_analysis(diff, current, last_year)
        analysis['emotional_growth'] = emotional_analysis
        
        city_analysis = self._connect_to_city_development(diff, city_context, year)
        analysis['city_connection'] = city_analysis
        
        recommendations = self._generate_recommendations(diff, city_context)
        analysis['recommendations'] = recommendations
        
        return analysis
    
    def _generate_emotional_analysis(self, diff, current, last_year):
        if diff['trend'] == 'improving':
            return {
                'title': '🎉 情绪成长分析',
                'summary': f'相比去年今日，您的情绪状态有明显提升！去年的您是{diff["last_year_emoji"]} {diff["last_year_emotion_cn"]}，今年是{diff["current_emoji"]} {diff["current_emotion_cn"]}。',
                'positive_indicators': [
                    '情绪指数上升',
                    '积极情绪占比增加',
                    '心态更加乐观'
                ],
                'growth_score': 85 if diff['difference_value'] >= 2 else 70
            }
        elif diff['trend'] == 'stable':
            return {
                'title': '📊 情绪稳定分析',
                'summary': f'您的情绪状态保持稳定。去年和今年都是{diff["current_emoji"]} {diff["current_emotion_cn"]}的状态。',
                'positive_indicators': [
                    '情绪稳定性良好',
                    '心态平和稳定',
                    '情绪管理能力强'
                ],
                'growth_score': 60
            }
        else:
            return {
                'title': '💛 情绪关怀分析',
                'summary': f'相比去年，您的情绪状态需要更多关注。去年是{diff["last_year_emoji"]} {diff["last_year_emotion_cn"]}，今年是{diff["current_emoji"]} {diff["current_emotion_cn"]}。',
                'care_indicators': [
                    '建议多关注自身情绪变化',
                    '可以尝试一些调节心情的活动',
                    '记得好好照顾自己'
                ],
                'growth_score': 40
            }
    
    def _connect_to_city_development(self, diff, city_context, year):
        if year >= 2026:
            milestones = city_context.get('milestones', [])
            
            if diff['is_positive']:
                return {
                    'title': '🏙️ 与城市共成长',
                    'summary': '2026年是长春城市发展的里程碑之年！地铁7号线通车、CBD核心区落成、创新中心揭牌等重大项目相继完成，城市面貌焕然一新。',
                    'connections': [
                        {
                            'milestone': '地铁7号线通车',
                            'impact': '通勤时间缩短30%，上班族压力减轻',
                            'emotion_link': '日常出行更顺畅，烦躁情绪减少'
                        },
                        {
                            'milestone': 'CBD核心区落成',
                            'impact': '城市新地标崛起',
                            'emotion_link': '城市自豪感提升，积极情绪增加'
                        },
                        {
                            'milestone': '创新中心揭牌',
                            'impact': '吸引更多人才和企业',
                            'emotion_link': '就业机会增加，焦虑感降低'
                        }
                    ],
                    'correlation': {
                        'text': '城市的快速发展为市民带来了更多便利和机遇，这与您情绪的积极变化可能存在一定关联。',
                        'confidence': 'high' if diff['trend'] == 'improving' else 'medium'
                    }
                }
            else:
                return {
                    'title': '🏙️ 城市发展背景',
                    'summary': '2026年长春城市发展迅速，但个人情绪可能受到多种因素影响。',
                    'context': [
                        '城市发展带来机遇的同时也可能带来一定压力',
                        '建议在快速变化中找到自己的节奏',
                        '适当的休息和调整同样重要'
                    ]
                }
        else:
            return {
                'title': '🏙️ 城市发展背景',
                'summary': '2025年是长春稳步发展的一年，城市基础设施建设有序推进。',
                'events': [
                    '地铁6号线一期通车试运行',
                    '智能产业园开园',
                    '各项民生工程持续推进'
                ]
            }
    
    def _generate_recommendations(self, diff, city_context):
        recommendations = []
        
        if diff['trend'] == 'improving':
            recommendations.append({
                'type': 'celebrate',
                'title': '✨ 庆祝成长',
                'content': '您的情绪状态有明显提升，这是值得庆祝的好事！继续保持积极的心态。',
                'action': '记录下让您感到开心的事情'
            })
            recommendations.append({
                'type': 'share',
                'title': '💝 分享快乐',
                'content': '好的情绪可以传染。尝试与家人朋友分享您的快乐，让幸福感加倍。',
                'action': '约朋友聚会或给家人打电话'
            })
        elif diff['trend'] == 'stable':
            recommendations.append({
                'type': 'maintain',
                'title': '⚖️ 保持平衡',
                'content': '情绪稳定是一种宝贵的状态。继续保持健康的生活习惯和积极的心态。',
                'action': '继续当前的良好习惯'
            })
            recommendations.append({
                'type': 'explore',
                'title': '🌟 探索新可能',
                'content': '稳定的同时也可以尝试一些新事物，为生活增添更多色彩。',
                'action': '尝试一个新的爱好或去一个新的地方'
            })
        else:
            recommendations.append({
                'type': 'care',
                'title': '💛 自我关怀',
                'content': '情绪暂时低落是正常的。请记得好好照顾自己，给自己更多的关爱和理解。',
                'action': '做一些让自己感到放松的事情'
            })
            recommendations.append({
                'type': 'connect',
                'title': '🤗 寻求支持',
                'content': '不要独自承受。与信任的人分享您的感受，或者寻求专业帮助都是很好的选择。',
                'action': '与朋友或家人聊聊天'
            })
            recommendations.append({
                'type': 'activity',
                'title': '🚶 小步行动',
                'content': '即使是很小的行动也能带来改变。尝试散步、听音乐或做一些简单的运动。',
                'action': '今天出去散步15分钟'
            })
        
        recommendations.append({
            'type': 'city',
            'title': '🏙️ 探索城市',
            'content': '长春正在快速发展，有很多新的地方可以探索。去新开通的地铁站、新开放的公园看看，可能会带来新的心情。',
            'action': '周末去一个新的地方探索'
        })
        
        return recommendations
    
    def generate_evolution_report(self, user_id, years=1):
        today = date.today()
        
        snapshots = []
        for i in range(years):
            try:
                compare_date = today.replace(year=today.year - (years - i))
            except ValueError:
                compare_date = today.replace(year=today.year - (years - i), day=28)
            
            snapshot = self.get_snapshot_by_date(user_id, compare_date)
            if snapshot:
                snapshots.append({
                    'year': compare_date.year,
                    'date': compare_date.isoformat(),
                    'snapshot': snapshot
                })
        
        city_growth = self.city_context.get_city_growth_context(today)
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'user_id': user_id,
            'time_span': f'{today.year - years} - {today.year}',
            'snapshots': snapshots,
            'city_growth_context': city_growth,
            'emotion_evolution': self._analyze_emotion_evolution(snapshots),
            'key_insights': self._extract_key_insights(snapshots, city_growth),
            'future_outlook': self._generate_future_outlook(snapshots, city_growth)
        }
        
        return report
    
    def _analyze_emotion_evolution(self, snapshots):
        if len(snapshots) < 2:
            return {'insufficient_data': True}
        
        evolution = {
            'emotions_by_year': {},
            'overall_trend': 'stable',
            'changes': []
        }
        
        for snap in snapshots:
            year = snap['year']
            emotion = snap['snapshot'].get('emotion', 'neutral')
            
            if year not in evolution['emotions_by_year']:
                evolution['emotions_by_year'][year] = {
                    'emotion': emotion,
                    'emotion_cn': snap['snapshot'].get('emotion_cn', emotion),
                    'emoji': snap['snapshot'].get('emotion_emoji', '😐'),
                    'confidence': snap['snapshot'].get('confidence', 0)
                }
        
        years = sorted(evolution['emotions_by_year'].keys())
        
        if len(years) >= 2:
            first = evolution['emotions_by_year'][years[0]]
            last = evolution['emotions_by_year'][years[-1]]
            
            emotion_values = {'happy': 2, 'surprise': 1, 'neutral': 0, 'fear': -1, 'sad': -2, 'angry': -2}
            
            first_val = emotion_values.get(first['emotion'], 0)
            last_val = emotion_values.get(last['emotion'], 0)
            
            if last_val > first_val:
                evolution['overall_trend'] = 'improving'
            elif last_val < first_val:
                evolution['overall_trend'] = 'declining'
            else:
                evolution['overall_trend'] = 'stable'
        
        return evolution
    
    def _extract_key_insights(self, snapshots, city_context):
        insights = []
        
        if len(snapshots) >= 2:
            insights.append({
                'type': 'time',
                'title': '⏰ 时间的力量',
                'content': f'从{snapshots[0]["year"]}年到{snapshots[-1]["year"]}年，时间见证了您的成长与变化。',
                'highlight': True
            })
        
        year = datetime.now().year
        if year >= 2026:
            insights.append({
                'type': 'city',
                'title': '🏙️ 城市里程碑',
                'content': '2026年是长春城市发展的关键之年。地铁7号线通车、CBD核心区落成、创新中心揭牌，城市面貌焕然一新。',
                'highlight': True
            })
            
            insights.append({
                'type': 'correlation',
                'title': '🔗 人与城共成长',
                'content': '城市的发展为每个人带来了更多的机遇和可能性。您的情绪变化可能与城市的发展节奏存在某种共鸣。',
                'highlight': False
            })
        
        return insights
    
    def _generate_future_outlook(self, snapshots, city_context):
        evolution = self._analyze_emotion_evolution(snapshots)
        
        outlook = {
            'predicted_emotion': 'neutral',
            'confidence': 'medium',
            'suggestions': [],
            'city_future': '长春将继续快速发展，2026年的多项里程碑项目将持续改善市民生活品质。'
        }
        
        if evolution.get('overall_trend') == 'improving':
            outlook['predicted_emotion'] = 'happy'
            outlook['suggestions'] = [
                '继续保持积极的生活态度',
                '与他人分享您的快乐',
                '尝试新的挑战和机遇'
            ]
        elif evolution.get('overall_trend') == 'stable':
            outlook['predicted_emotion'] = 'neutral'
            outlook['suggestions'] = [
                '保持当前的平衡状态',
                '适度探索新事物',
                '关注自我成长'
            ]
        else:
            outlook['predicted_emotion'] = 'neutral'
            outlook['suggestions'] = [
                '更多关注自我关怀',
                '建立支持性的社交网络',
                '必要时寻求专业帮助'
            ]
        
        return outlook
