from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
import random
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class PlaceCategory(Enum):
    NATURE = "nature"
    CULTURE = "culture"
    SHOPPING = "shopping"
    FOOD = "food"
    ENTERTAINMENT = "entertainment"
    SPORTS = "sports"


class RecommendationReason(Enum):
    MOOD_MATCH = "mood_match"
    SEASONAL_HIGHLIGHT = "seasonal_highlight"
    WEATHER_SUITABLE = "weather_suitable"
    DISTANCE_CONVENIENT = "distance_convenient"
    NEWLY_OPENED = "newly_opened"


@dataclass
class HotSpot:
    id: str
    name: str
    name_cn: str
    description: str
    category: PlaceCategory
    seasons: List[str]
    address: str
    district: str
    distance_km: float
    mood_fit: Dict[str, float]
    tags: List[str]
    weather_suitability: Dict[str, float]
    best_time: str
    avg_duration_hours: float
    estimated_cost: str
    rating: float
    review_count: int
    is_newly_opened: bool = False
    opening_date: Optional[str] = None
    special_features: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            'id': self.id,
            'name': self.name,
            'name_cn': self.name_cn,
            'description': self.description,
            'category': self.category.value,
            'seasons': self.seasons,
            'address': self.address,
            'district': self.district,
            'distance_km': self.distance_km,
            'mood_fit': self.mood_fit,
            'tags': self.tags,
            'weather_suitability': self.weather_suitability,
            'best_time': self.best_time,
            'avg_duration_hours': self.avg_duration_hours,
            'estimated_cost': self.estimated_cost,
            'rating': self.rating,
            'review_count': self.review_count,
            'is_newly_opened': self.is_newly_opened,
            'special_features': self.special_features
        }
    
    def get_mood_score(self, emotion: str) -> float:
        return self.mood_fit.get(emotion, 0.5)
    
    def get_weather_score(self, weather_type: str) -> float:
        return self.weather_suitability.get(weather_type, 0.5)
    
    def is_in_season(self, month: int) -> bool:
        season = self._month_to_season(month)
        return season in self.seasons
    
    def _month_to_season(self, month: int) -> str:
        if 3 <= month <= 5:
            return 'spring'
        elif 6 <= month <= 8:
            return 'summer'
        elif 9 <= month <= 11:
            return 'autumn'
        else:
            return 'winter'


@dataclass
class Recommendation:
    spot: HotSpot
    score: float
    reasons: List[RecommendationReason]
    reason_descriptions: List[str]
    recommended_at: datetime = field(default_factory=datetime.now)
    weather_context: Optional[Dict] = None
    emotion_context: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        return {
            'spot': self.spot.to_dict(),
            'score': self.score,
            'reasons': [r.value for r in self.reasons],
            'reason_descriptions': self.reason_descriptions,
            'recommended_at': self.recommended_at.isoformat(),
            'weather_context': self.weather_context,
            'emotion_context': self.emotion_context
        }


class ChangchunHotSpots:
    def __init__(self):
        self.spots = self._init_hot_spots()
    
    def _init_hot_spots(self) -> List[HotSpot]:
        spots = []
        
        spots.append(HotSpot(
            id='cc_001',
            name='Xinmin Square Cherry Blossoms',
            name_cn='新民广场春樱',
            description='新民广场是长春市中心的标志性地标，每年春季樱花盛开时节，广场周围的樱花树竞相绽放，粉色花海与欧式建筑相映成趣，成为市民和游客打卡拍照的热门地点。',
            category=PlaceCategory.NATURE,
            seasons=['spring'],
            address='朝阳区新民广场',
            district='chaoyang',
            distance_km=2.5,
            mood_fit={
                'sad': 0.9,
                'angry': 0.7,
                'fear': 0.8,
                'neutral': 0.85,
                'happy': 0.95,
                'surprise': 0.9
            },
            tags=['樱花', '春季', '拍照', '城市地标', '免费'],
            weather_suitability={
                'sunny': 1.0,
                'partly_cloudy': 0.95,
                'cloudy': 0.7,
                'light_rain': 0.4,
                'heavy_rain': 0.1,
                'snow': 0.3
            },
            best_time='4月中旬至5月初',
            avg_duration_hours=1.5,
            estimated_cost='免费',
            rating=4.8,
            review_count=12580,
            special_features=['春季限定', '拍照圣地', '历史文化氛围']
        ))
        
        spots.append(HotSpot(
            id='cc_002',
            name='Jingyuetan National Forest Park',
            name_cn='净月潭国家森林公园',
            description='净月潭是长春最著名的生态旅游景区，被誉为"台湾日月潭姊妹潭"。春季的净月潭，万物复苏，湖水清澈，森林氧吧令人心旷神怡，是远离城市喧嚣、放松身心的绝佳去处。',
            category=PlaceCategory.NATURE,
            seasons=['spring', 'summer', 'autumn'],
            address='净月开发区净月大街5840号',
            district='jingyue',
            distance_km=18.0,
            mood_fit={
                'sad': 0.95,
                'angry': 0.85,
                'fear': 0.8,
                'neutral': 0.9,
                'happy': 0.95,
                'surprise': 0.9
            },
            tags=['森林', '湖泊', '生态', '徒步', '骑行', '5A级景区'],
            weather_suitability={
                'sunny': 1.0,
                'partly_cloudy': 0.95,
                'cloudy': 0.8,
                'light_rain': 0.6,
                'heavy_rain': 0.2,
                'snow': 0.7
            },
            best_time='四季皆宜，春秋最佳',
            avg_duration_hours=4.0,
            estimated_cost='门票约30元',
            rating=4.9,
            review_count=28650,
            special_features=['森林氧吧', '骑行路线', '野餐区域', '游船']
        ))
        
        spots.append(HotSpot(
            id='cc_003',
            name='Nanxi Wetland Park',
            name_cn='南溪湿地公园',
            description='南溪湿地公园是长春市最大的城市湿地公园，2026年二期开放后成为市民休闲娱乐的新热点。公园内芦苇荡、荷花池、木栈道构成了美丽的生态画卷，是观鸟、散步、放松心情的好地方。',
            category=PlaceCategory.NATURE,
            seasons=['spring', 'summer', 'autumn'],
            address='南关区南四环路',
            district='nanguan',
            distance_km=8.0,
            mood_fit={
                'sad': 0.92,
                'angry': 0.8,
                'fear': 0.75,
                'neutral': 0.88,
                'happy': 0.9,
                'surprise': 0.85
            },
            tags=['湿地', '观鸟', '生态', '木栈道', '免费', '2026年新开放'],
            weather_suitability={
                'sunny': 0.95,
                'partly_cloudy': 0.9,
                'cloudy': 0.85,
                'light_rain': 0.5,
                'heavy_rain': 0.2,
                'snow': 0.4
            },
            best_time='4月至10月',
            avg_duration_hours=2.5,
            estimated_cost='免费',
            rating=4.7,
            review_count=8920,
            is_newly_opened=True,
            opening_date='2026-06-01',
            special_features=['2026年新开放', '观鸟圣地', '儿童游乐区', '健身步道']
        ))
        
        spots.append(HotSpot(
            id='cc_004',
            name='Thisbook (Ziyi Road)',
            name_cn='这有山（自持山路）',
            description='这有山是长春最具特色的室内文旅商业综合体，将山城街巷、特色美食、文创店铺、休闲娱乐融为一体。即使在阴雨天，也能在这里找到属于自己的小确幸，是治愈系打卡圣地。',
            category=PlaceCategory.ENTERTAINMENT,
            seasons=['spring', 'summer', 'autumn', 'winter'],
            address='朝阳区自持山路10号',
            district='chaoyang',
            distance_km=5.0,
            mood_fit={
                'sad': 0.85,
                'angry': 0.75,
                'fear': 0.7,
                'neutral': 0.9,
                'happy': 0.95,
                'surprise': 0.92
            },
            tags=['文创', '美食', '打卡', '室内', '网红店', '文艺'],
            weather_suitability={
                'sunny': 0.9,
                'partly_cloudy': 0.9,
                'cloudy': 0.95,
                'light_rain': 1.0,
                'heavy_rain': 1.0,
                'snow': 0.95
            },
            best_time='全年皆宜，雨天最佳',
            avg_duration_hours=3.0,
            estimated_cost='人均50-200元',
            rating=4.8,
            review_count=15680,
            special_features=['室内不受天气影响', '山城风格', '特色美食', '文创店铺']
        ))
        
        spots.append(HotSpot(
            id='cc_005',
            name='Changchun Book City',
            name_cn='长春书城',
            description='长春书城是吉林省最大的图书零售中心，也是市民文化生活的重要场所。在这里，你可以在书海中畅游，找到心灵的慰藉。书城还设有咖啡区、文创区，是阅读、工作、放松的好地方。',
            category=PlaceCategory.CULTURE,
            seasons=['spring', 'summer', 'autumn', 'winter'],
            address='南关区重庆路518号',
            district='nanguan',
            distance_km=3.5,
            mood_fit={
                'sad': 0.88,
                'angry': 0.7,
                'fear': 0.75,
                'neutral': 0.92,
                'happy': 0.85,
                'surprise': 0.8
            },
            tags=['书店', '阅读', '咖啡', '安静', '文化'],
            weather_suitability={
                'sunny': 0.85,
                'partly_cloudy': 0.9,
                'cloudy': 0.95,
                'light_rain': 1.0,
                'heavy_rain': 1.0,
                'snow': 0.95
            },
            best_time='全年皆宜',
            avg_duration_hours=2.0,
            estimated_cost='人均30-100元',
            rating=4.6,
            review_count=6850,
            special_features=['安静环境', '咖啡区', '文创产品', '阅读空间']
        ))
        
        spots.append(HotSpot(
            id='cc_006',
            name='Guilin Road Food Street',
            name_cn='桂林路美食街',
            description='桂林路是长春最著名的美食街之一，汇聚了各地特色美食、网红小吃、甜品店。从传统东北菜到时尚日韩料理，从路边摊到精致餐厅，这里是美食爱好者的天堂，也是治愈心情的好去处。',
            category=PlaceCategory.FOOD,
            seasons=['spring', 'summer', 'autumn', 'winter'],
            address='朝阳区桂林路',
            district='chaoyang',
            distance_km=4.0,
            mood_fit={
                'sad': 0.82,
                'angry': 0.85,
                'fear': 0.65,
                'neutral': 0.85,
                'happy': 0.95,
                'surprise': 0.9
            },
            tags=['美食', '网红店', '小吃', '年轻人聚集地', '热闹'],
            weather_suitability={
                'sunny': 0.95,
                'partly_cloudy': 0.9,
                'cloudy': 0.8,
                'light_rain': 0.6,
                'heavy_rain': 0.3,
                'snow': 0.5
            },
            best_time='10:00-22:00',
            avg_duration_hours=2.0,
            estimated_cost='人均30-100元',
            rating=4.7,
            review_count=18920,
            special_features=['美食天堂', '网红打卡', '年轻人聚集地', '夜宵圣地']
        ))
        
        spots.append(HotSpot(
            id='cc_007',
            name='Yitong River Ecological Belt',
            name_cn='伊通河生态带',
            description='伊通河是长春的母亲河，经过多年综合治理，已成为城市生态休闲的重要廊道。春季的伊通河，两岸柳树抽芽，桃花盛开，是散步、跑步、骑行的绝佳路线，适合放松心情、舒缓压力。',
            category=PlaceCategory.SPORTS,
            seasons=['spring', 'summer', 'autumn'],
            address='南关区伊通河沿线',
            district='nanguan',
            distance_km=3.0,
            mood_fit={
                'sad': 0.9,
                'angry': 0.82,
                'fear': 0.7,
                'neutral': 0.88,
                'happy': 0.9,
                'surprise': 0.85
            },
            tags=['河流', '跑步', '骑行', '散步', '免费', '生态'],
            weather_suitability={
                'sunny': 1.0,
                'partly_cloudy': 0.95,
                'cloudy': 0.8,
                'light_rain': 0.5,
                'heavy_rain': 0.2,
                'snow': 0.4
            },
            best_time='5:00-20:00',
            avg_duration_hours=1.5,
            estimated_cost='免费',
            rating=4.5,
            review_count=4560,
            special_features=['母亲河', '健身步道', '自行车道', '夜景优美']
        ))
        
        spots.append(HotSpot(
            id='cc_008',
            name='Jilin Provincial Museum',
            name_cn='吉林省博物院',
            description='吉林省博物院是了解东北历史文化的重要窗口，收藏了大量珍贵文物。在这里，你可以沉浸在历史的长河中，暂时忘却烦恼。博物院新馆建筑现代，展览丰富，是文化爱好者的好去处。',
            category=PlaceCategory.CULTURE,
            seasons=['spring', 'summer', 'autumn', 'winter'],
            address='净月开发区永顺路1666号',
            district='jingyue',
            distance_km=15.0,
            mood_fit={
                'sad': 0.85,
                'angry': 0.75,
                'fear': 0.7,
                'neutral': 0.9,
                'happy': 0.85,
                'surprise': 0.88
            },
            tags=['博物馆', '历史', '文化', '免费', '学习'],
            weather_suitability={
                'sunny': 0.85,
                'partly_cloudy': 0.9,
                'cloudy': 0.95,
                'light_rain': 1.0,
                'heavy_rain': 1.0,
                'snow': 0.95
            },
            best_time='9:00-16:30（周一闭馆）',
            avg_duration_hours=3.0,
            estimated_cost='免费（需预约）',
            rating=4.8,
            review_count=9850,
            special_features=['免费参观', '历史文化', '新馆建筑', '临时展览']
        ))
        
        return spots
    
    def get_all_spots(self) -> List[HotSpot]:
        return self.spots
    
    def get_seasonal_spots(self, month: int) -> List[HotSpot]:
        return [spot for spot in self.spots if spot.is_in_season(month)]
    
    def get_spot_by_id(self, spot_id: str) -> Optional[HotSpot]:
        for spot in self.spots:
            if spot.id == spot_id:
                return spot
        return None
    
    def get_spots_by_category(self, category: PlaceCategory) -> List[HotSpot]:
        return [spot for spot in self.spots if spot.category == category]
    
    def get_spots_by_mood(self, emotion: str, min_score: float = 0.7) -> List[HotSpot]:
        return [spot for spot in self.spots if spot.get_mood_score(emotion) >= min_score]
    
    def get_newly_opened_spots(self) -> List[HotSpot]:
        return [spot for spot in self.spots if spot.is_newly_opened]


class GaodeMapAPIMock:
    def __init__(self):
        self.hot_spots = ChangchunHotSpots()
    
    def search_nearby_places(self, 
                              location: str = 'chaoyang',
                              category: Optional[str] = None,
                              radius_km: float = 20.0) -> List[Dict]:
        
        spots = self.hot_spots.get_all_spots()
        
        if category:
            try:
                cat_enum = PlaceCategory(category)
                spots = [s for s in spots if s.category == cat_enum]
            except ValueError:
                pass
        
        spots = [s for s in spots if s.distance_km <= radius_km]
        spots.sort(key=lambda x: x.distance_km)
        
        return [spot.to_dict() for spot in spots]
    
    def get_place_details(self, place_id: str) -> Optional[Dict]:
        spot = self.hot_spots.get_spot_by_id(place_id)
        if spot:
            return spot.to_dict()
        return None
    
    def get_directions(self, 
                        origin: str, 
                        destination: str,
                        mode: str = 'driving') -> Dict:
        
        spot = self.hot_spots.get_spot_by_id(destination)
        distance_km = spot.distance_km if spot else 10.0
        
        duration_minutes = {
            'driving': int(distance_km * 3),
            'transit': int(distance_km * 5),
            'walking': int(distance_km * 15),
            'cycling': int(distance_km * 8)
        }.get(mode, int(distance_km * 3))
        
        return {
            'origin': origin,
            'destination': destination,
            'distance_km': round(distance_km, 1),
            'duration_minutes': duration_minutes,
            'mode': mode,
            'routes': [
                {
                    'distance': f'{distance_km}公里',
                    'duration': f'{duration_minutes}分钟',
                    'steps': ['模拟路线步骤1', '模拟路线步骤2', '模拟路线步骤3']
                }
            ]
        }
    
    def get_weather_impact(self, weather_type: str, spot_id: str) -> float:
        spot = self.hot_spots.get_spot_by_id(spot_id)
        if spot:
            return spot.get_weather_score(weather_type)
        return 0.5


class RoamingRecommendationEngine:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.hot_spots = ChangchunHotSpots()
        self.map_api = GaodeMapAPIMock()
        
        self.weights = self.config.get('weights', {
            'mood_fit': 0.35,
            'seasonal': 0.25,
            'weather': 0.2,
            'distance': 0.15,
            'rating': 0.05
        })
        
        self.emotion_category_map = {
            'sad': ['nature', 'culture', 'food'],
            'angry': ['nature', 'sports', 'entertainment'],
            'fear': ['nature', 'culture'],
            'neutral': ['nature', 'culture', 'entertainment'],
            'happy': ['entertainment', 'food', 'nature'],
            'surprise': ['entertainment', 'food', 'nature']
        }
    
    def recommend(self,
                  current_emotion: str,
                  weather_condition: Optional[Dict] = None,
                  user_location: str = 'chaoyang',
                  max_results: int = 5) -> List[Recommendation]:
        
        candidates = self._get_initial_candidates(current_emotion, weather_condition)
        
        scored_candidates = []
        for spot in candidates:
            score, reasons, descriptions = self._calculate_score(
                spot, current_emotion, weather_condition
            )
            scored_candidates.append((spot, score, reasons, descriptions))
        
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for spot, score, reasons, descriptions in scored_candidates[:max_results]:
            recommendations.append(Recommendation(
                spot=spot,
                score=round(score, 2),
                reasons=reasons,
                reason_descriptions=descriptions,
                weather_context=weather_condition,
                emotion_context={'emotion': current_emotion}
            ))
        
        return recommendations
    
    def _get_initial_candidates(self, 
                                 emotion: str, 
                                 weather_condition: Optional[Dict]) -> List[HotSpot]:
        
        candidates = self.hot_spots.get_all_spots()
        
        current_month = datetime.now().month
        
        if current_month == 5:
            filtered = []
            for spot in candidates:
                if self._is_spring_suitable(spot):
                    filtered.append(spot)
            if filtered:
                candidates = filtered
        
        seasonal_spots = self.hot_spots.get_seasonal_spots(current_month)
        seasonal_ids = {s.id for s in seasonal_spots}
        
        mood_categories = self.emotion_category_map.get(emotion, ['nature', 'culture'])
        category_spots = []
        for cat_str in mood_categories:
            try:
                cat = PlaceCategory(cat_str)
                category_spots.extend(self.hot_spots.get_spots_by_category(cat))
            except ValueError:
                pass
        
        category_ids = {s.id for s in category_spots}
        
        filtered = []
        for spot in candidates:
            is_seasonal = spot.id in seasonal_ids
            is_category = spot.id in category_ids
            is_indoor = self._is_indoor_spot(spot)
            
            if weather_condition:
                weather_type = weather_condition.get('weather_type', 'sunny')
                if self._should_exclude_outdoor(weather_type, is_indoor, spot):
                    continue
            
            score = 0
            if is_seasonal:
                score += 2
            if is_category:
                score += 3
            if spot.is_newly_opened:
                score += 1
            
            if score > 0:
                filtered.append((spot, score))
        
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        return [s for s, _ in filtered] if filtered else candidates
    
    def _is_spring_suitable(self, spot: HotSpot) -> bool:
        return 'spring' in spot.seasons
    
    def _is_indoor_spot(self, spot: HotSpot) -> bool:
        indoor_categories = [
            PlaceCategory.CULTURE,
            PlaceCategory.ENTERTAINMENT
        ]
        
        if spot.id in ['cc_004', 'cc_005', 'cc_008']:
            return True
        
        return spot.category in indoor_categories
    
    def _should_exclude_outdoor(self, 
                                 weather_type: str, 
                                 is_indoor: bool, 
                                 spot: HotSpot) -> bool:
        if is_indoor:
            return False
        
        bad_weather = ['heavy_rain', 'snow', 'light_rain', 'foggy']
        if weather_type in bad_weather:
            if spot.get_weather_score(weather_type) < 0.6:
                return True
        
        return False
    
    def _calculate_score(self,
                         spot: HotSpot,
                         emotion: str,
                         weather_condition: Optional[Dict]) -> tuple:
        
        total_score = 0.0
        reasons = []
        descriptions = []
        
        mood_score = spot.get_mood_score(emotion)
        total_score += mood_score * self.weights['mood_fit']
        
        if mood_score >= 0.85:
            reasons.append(RecommendationReason.MOOD_MATCH)
            descriptions.append(f'该地点非常适合{self._get_emotion_cn(emotion)}时前往')
        elif mood_score >= 0.7:
            reasons.append(RecommendationReason.MOOD_MATCH)
            descriptions.append(f'该地点适合{self._get_emotion_cn(emotion)}时前往')
        
        current_month = datetime.now().month
        if spot.is_in_season(current_month):
            seasonal_score = 1.0
            reasons.append(RecommendationReason.SEASONAL_HIGHLIGHT)
            descriptions.append(f'{self._get_season_cn(current_month)}是该地点的最佳季节')
        else:
            seasonal_score = 0.5
        total_score += seasonal_score * self.weights['seasonal']
        
        if weather_condition:
            weather_type = weather_condition.get('weather_type', 'sunny')
            is_indoor = self._is_indoor_spot(spot)
            
            weather_score, weather_adjustment = self._calculate_weather_adjusted_score(
                spot, weather_type, is_indoor
            )
            total_score += weather_score * self.weights['weather']
            
            if weather_adjustment:
                reasons.append(RecommendationReason.WEATHER_SUITABLE)
                descriptions.append(weather_adjustment)
        else:
            total_score += 0.7 * self.weights['weather']
        
        distance_score = max(0.5, 1.0 - spot.distance_km / 30.0)
        total_score += distance_score * self.weights['distance']
        
        if spot.distance_km <= 5.0:
            reasons.append(RecommendationReason.DISTANCE_CONVENIENT)
            descriptions.append(f'距离仅{spot.distance_km}公里，出行便利')
        
        rating_score = spot.rating / 5.0
        total_score += rating_score * self.weights['rating']
        
        if spot.is_newly_opened:
            total_score += 0.1
            reasons.append(RecommendationReason.NEWLY_OPENED)
            descriptions.append('该地点是2026年新开放的热门打卡地')
        
        total_score = min(1.0, total_score)
        
        return total_score, reasons, descriptions
    
    def _calculate_weather_adjusted_score(self,
                                           spot: HotSpot,
                                           weather_type: str,
                                           is_indoor: bool) -> tuple:
        
        base_score = spot.get_weather_score(weather_type)
        adjustment_description = None
        
        rainy_weather = ['light_rain', 'heavy_rain', 'foggy']
        snowy_weather = ['snow']
        bad_weather = rainy_weather + snowy_weather
        
        if weather_type in bad_weather:
            if is_indoor:
                boost_factor = self._get_indoor_boost_factor(spot, weather_type)
                adjusted_score = min(1.0, base_score * boost_factor)
                
                weather_cn = self._get_weather_cn(weather_type)
                if weather_type in rainy_weather:
                    adjustment_description = f'当前{weather_cn}，{spot.name_cn}是室内场所，不受天气影响'
                else:
                    adjustment_description = f'当前{weather_cn}，{spot.name_cn}是室内温暖场所'
                
                return adjusted_score, adjustment_description
            else:
                penalty_factor = self._get_outdoor_penalty_factor(weather_type)
                adjusted_score = base_score * penalty_factor
                
                return adjusted_score, None
        
        if base_score >= 0.9:
            weather_cn = self._get_weather_cn(weather_type)
            adjustment_description = f'当前{weather_cn}非常适合前往'
            return base_score, adjustment_description
        
        return base_score, None
    
    def _get_indoor_boost_factor(self, spot: HotSpot, weather_type: str) -> float:
        if spot.id in ['cc_004']:
            return 1.5
        elif spot.id in ['cc_005']:
            return 1.4
        elif spot.id in ['cc_008']:
            return 1.3
        elif spot.category in [PlaceCategory.CULTURE, PlaceCategory.ENTERTAINMENT]:
            return 1.2
        else:
            return 1.1
    
    def _get_outdoor_penalty_factor(self, weather_type: str) -> float:
        if weather_type == 'heavy_rain':
            return 0.5
        elif weather_type == 'snow':
            return 0.6
        elif weather_type == 'light_rain':
            return 0.7
        elif weather_type == 'foggy':
            return 0.75
        else:
            return 0.8
    
    def _get_emotion_cn(self, emotion: str) -> str:
        return EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
    
    def _get_season_cn(self, month: int) -> str:
        if 3 <= month <= 5:
            return '春季'
        elif 6 <= month <= 8:
            return '夏季'
        elif 9 <= month <= 11:
            return '秋季'
        else:
            return '冬季'
    
    def _get_weather_cn(self, weather_type: str) -> Dict:
        weather_map = {
            'sunny': '晴天',
            'partly_cloudy': '多云',
            'cloudy': '阴天',
            'light_rain': '小雨',
            'heavy_rain': '大雨',
            'snow': '下雪',
            'foggy': '雾天'
        }
        return weather_map.get(weather_type, weather_type)
    
    def get_spot_details(self, spot_id: str) -> Optional[HotSpot]:
        return self.hot_spots.get_spot_by_id(spot_id)


class CityRoamingMode:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.recommendation_engine = RoamingRecommendationEngine(config)
        self.map_api = GaodeMapAPIMock()
        
        self.trigger_thresholds = self.config.get('trigger_thresholds', {
            'consecutive_sad_frames': 8,
            'min_confidence': 40.0,
            'duration_minutes': 5
        })
        
        self._recommendation_history: List[Dict] = []
        self._user_feedback: Dict[str, str] = {}
        self._callbacks: List[Callable] = []
    
    def add_roaming_callback(self, callback: Callable):
        self._callbacks.append(callback)
    
    def should_trigger(self, 
                        consecutive_sad: int,
                        current_emotion: str,
                        confidence: float,
                        duration_minutes: float = 0) -> bool:
        
        negative_emotions = ['sad', 'angry', 'fear']
        
        if current_emotion not in negative_emotions:
            return False
        
        if confidence < self.trigger_thresholds['min_confidence']:
            return False
        
        if consecutive_sad >= self.trigger_thresholds['consecutive_sad_frames']:
            return True
        
        if duration_minutes >= self.trigger_thresholds['duration_minutes']:
            return True
        
        return False
    
    def get_recommendations(self,
                             current_emotion: str,
                             weather_condition: Optional[Dict] = None,
                             user_location: str = 'chaoyang') -> Dict:
        
        recommendations = self.recommendation_engine.recommend(
            current_emotion=current_emotion,
            weather_condition=weather_condition,
            user_location=user_location
        )
        
        result = {
            'triggered': True,
            'trigger_reason': self._generate_trigger_reason(current_emotion),
            'recommendations': [rec.to_dict() for rec in recommendations],
            'recommendation_count': len(recommendations),
            'generated_at': datetime.now().isoformat(),
            'city_context': self._get_city_context()
        }
        
        self._recommendation_history.append({
            'timestamp': datetime.now(),
            'emotion': current_emotion,
            'recommendations': [r.spot.id for r in recommendations]
        })
        
        for callback in self._callbacks:
            try:
                callback(result)
            except Exception as e:
                print(f"城市漫游回调执行失败: {e}")
        
        return result
    
    def _generate_trigger_reason(self, emotion: str) -> str:
        emotion_cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        
        reasons = {
            'sad': f'检测到您的情绪持续{emotion_cn}，长春有很多美丽的地方可以帮助您放松心情',
            'angry': f'检测到您的情绪有些{emotion_cn}，建议去外面走走，换个环境可能会让心情好一些',
            'fear': f'检测到您的情绪有些{emotion_cn}，去熟悉的地方或者美丽的自然环境可能会让您感到安心'
        }
        
        return reasons.get(emotion, f'检测到您的情绪状态，为您推荐长春的一些好去处')
    
    def _get_city_context(self) -> Dict:
        current_month = datetime.now().month
        is_2026 = datetime.now().year >= 2026
        
        context = {
            'current_month': current_month,
            'season': self._get_season_cn(current_month),
            'is_2026_milestone_year': is_2026,
            'city_highlights': []
        }
        
        if is_2026 and 3 <= current_month <= 5:
            context['city_highlights'] = [
                '地铁7号线已通车，出行更加便捷',
                'CBD核心区落成，城市面貌焕然一新',
                '南溪湿地公园二期开放，新增更多休闲空间'
            ]
        
        return context
    
    def _get_season_cn(self, month: int) -> str:
        if 3 <= month <= 5:
            return '春季'
        elif 6 <= month <= 8:
            return '夏季'
        elif 9 <= month <= 11:
            return '秋季'
        else:
            return '冬季'
    
    def record_feedback(self, 
                        recommendation_id: str, 
                        feedback: str,
                        user_id: int = 0) -> bool:
        
        self._user_feedback[recommendation_id] = {
            'feedback': feedback,
            'user_id': user_id,
            'timestamp': datetime.now()
        }
        return True
    
    def get_recommendation_history(self, limit: int = 10) -> List[Dict]:
        return self._recommendation_history[-limit:]
    
    def get_directions(self, 
                       spot_id: str,
                       origin: str = 'chaoyang',
                       mode: str = 'driving') -> Optional[Dict]:
        return self.map_api.get_directions(origin, spot_id, mode)
