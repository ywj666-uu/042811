import sqlite3
import json
import os
from datetime import datetime, date, timedelta
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
from typing import Dict, List, Optional, Any

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG, DATABASE_CONFIG


class VoiceEmotionDatabase:
    def __init__(self, db_path=None):
        self.db_path = db_path or DATABASE_CONFIG.get('db_path', 'data/emotion_app.db')
        self._ensure_db_directory()
        self._init_database()
    
    def _ensure_db_directory(self):
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
    
    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _init_database(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS voice_emotion_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    session_id TEXT,
                    emotion TEXT NOT NULL,
                    emotion_cn TEXT,
                    confidence REAL,
                    predictions_json TEXT,
                    speech_rate_category TEXT,
                    pitch_level_category TEXT,
                    pitch_variation_category TEXT,
                    pause_category TEXT,
                    raw_features_json TEXT,
                    audio_duration REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date TEXT,
                    hour INTEGER,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS multimodal_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    session_id TEXT,
                    text_content TEXT,
                    text_emotion TEXT,
                    text_confidence REAL,
                    voice_emotion TEXT,
                    voice_confidence REAL,
                    facial_emotion TEXT,
                    facial_confidence REAL,
                    final_emotion TEXT,
                    final_emotion_cn TEXT,
                    final_confidence REAL,
                    has_contradiction INTEGER DEFAULT 0,
                    contradiction_pattern TEXT,
                    llm_analysis_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS emotion_daily_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    date TEXT UNIQUE,
                    dominant_emotion TEXT,
                    dominant_emotion_cn TEXT,
                    emotion_distribution_json TEXT,
                    total_records INTEGER DEFAULT 0,
                    voice_records INTEGER DEFAULT 0,
                    text_records INTEGER DEFAULT 0,
                    facial_records INTEGER DEFAULT 0,
                    avg_confidence REAL,
                    has_contradictions INTEGER DEFAULT 0,
                    contradiction_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_voice_date ON voice_emotion_records(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_voice_user ON voice_emotion_records(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_voice_created ON voice_emotion_records(created_at)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_date ON multimodal_snapshots(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_summary_date ON emotion_daily_summaries(date)')
            
            conn.commit()
    
    def insert_voice_record(self, user_id, emotion_data, session_id=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            now = datetime.now()
            
            cursor.execute('''
                INSERT INTO voice_emotion_records (
                    user_id, session_id, emotion, emotion_cn, confidence,
                    predictions_json, speech_rate_category, pitch_level_category,
                    pitch_variation_category, pause_category, raw_features_json,
                    audio_duration, created_at, date, hour
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                session_id,
                emotion_data.get('emotion', 'neutral'),
                emotion_data.get('emotion_cn'),
                emotion_data.get('confidence', 0.0),
                json.dumps(emotion_data.get('predictions', {})),
                emotion_data.get('voice_indicators', {}).get('speech_rate'),
                emotion_data.get('voice_indicators', {}).get('pitch_level'),
                emotion_data.get('voice_indicators', {}).get('pitch_variation'),
                emotion_data.get('voice_indicators', {}).get('pause_pattern'),
                json.dumps(emotion_data.get('voice_features', {}).get('raw_features', {})),
                emotion_data.get('audio_duration'),
                now.isoformat(),
                now.strftime('%Y-%m-%d'),
                now.hour
            ))
            
            record_id = cursor.lastrowid
            conn.commit()
            
            return record_id
    
    def insert_multimodal_snapshot(self, user_id, fusion_result, session_id=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            now = datetime.now()
            
            cursor.execute('''
                INSERT INTO multimodal_snapshots (
                    user_id, session_id, text_content,
                    text_emotion, text_confidence,
                    voice_emotion, voice_confidence,
                    facial_emotion, facial_confidence,
                    final_emotion, final_emotion_cn, final_confidence,
                    has_contradiction, contradiction_pattern,
                    llm_analysis_json, created_at, date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                session_id,
                fusion_result.get('text_content'),
                fusion_result.get('text_emotion'),
                fusion_result.get('text_confidence'),
                fusion_result.get('voice_emotion'),
                fusion_result.get('voice_confidence'),
                fusion_result.get('facial_emotion'),
                fusion_result.get('facial_confidence'),
                fusion_result.get('final_emotion'),
                fusion_result.get('final_emotion_cn'),
                fusion_result.get('confidence'),
                1 if fusion_result.get('has_contradiction') else 0,
                fusion_result.get('contradiction_pattern'),
                json.dumps(fusion_result.get('llm_analysis', {})),
                now.isoformat(),
                now.strftime('%Y-%m-%d')
            ))
            
            snapshot_id = cursor.lastrowid
            conn.commit()
            
            return snapshot_id
    
    def get_records_by_date(self, user_id, target_date):
        if isinstance(target_date, date):
            date_str = target_date.strftime('%Y-%m-%d')
        else:
            date_str = str(target_date)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM voice_emotion_records 
                WHERE user_id = ? AND date = ?
                ORDER BY created_at
            ''', (user_id, date_str))
            
            rows = cursor.fetchall()
            
            return [self._row_to_dict(row) for row in rows]
    
    def get_records_by_date_range(self, user_id, start_date, end_date):
        if isinstance(start_date, date):
            start_str = start_date.strftime('%Y-%m-%d')
        else:
            start_str = str(start_date)
        
        if isinstance(end_date, date):
            end_str = end_date.strftime('%Y-%m-%d')
        else:
            end_str = str(end_date)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM voice_emotion_records 
                WHERE user_id = ? AND date >= ? AND date <= ?
                ORDER BY created_at
            ''', (user_id, start_str, end_str))
            
            rows = cursor.fetchall()
            
            return [self._row_to_dict(row) for row in rows]
    
    def get_snapshot_by_date(self, user_id, target_date):
        if isinstance(target_date, date):
            date_str = target_date.strftime('%Y-%m-%d')
        else:
            date_str = str(target_date)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM multimodal_snapshots 
                WHERE user_id = ? AND date = ?
                ORDER BY created_at DESC
                LIMIT 1
            ''', (user_id, date_str))
            
            row = cursor.fetchone()
            
            return self._row_to_dict(row) if row else None
    
    def get_daily_summary(self, user_id, target_date):
        if isinstance(target_date, date):
            date_str = target_date.strftime('%Y-%m-%d')
        else:
            date_str = str(target_date)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM emotion_daily_summaries 
                WHERE user_id = ? AND date = ?
            ''', (user_id, date_str))
            
            row = cursor.fetchone()
            
            if row:
                return self._row_to_dict(row)
            
            return self._generate_summary_on_demand(user_id, date_str, conn)
    
    def _generate_summary_on_demand(self, user_id, date_str, conn):
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT emotion, COUNT(*) as cnt, AVG(confidence) as avg_conf
            FROM voice_emotion_records 
            WHERE user_id = ? AND date = ?
            GROUP BY emotion
        ''', (user_id, date_str))
        
        emotion_counts = {}
        total_records = 0
        
        for row in cursor.fetchall():
            emotion = row['emotion']
            emotion_counts[emotion] = {
                'count': row['cnt'],
                'avg_confidence': row['avg_conf']
            }
            total_records += row['cnt']
        
        if total_records == 0:
            return None
        
        cursor.execute('''
            SELECT COUNT(*) as voice_count
            FROM voice_emotion_records 
            WHERE user_id = ? AND date = ?
        ''', (user_id, date_str))
        voice_count = cursor.fetchone()['voice_count']
        
        cursor.execute('''
            SELECT COUNT(*) as contradiction_count
            FROM multimodal_snapshots 
            WHERE user_id = ? AND date = ? AND has_contradiction = 1
        ''', (user_id, date_str))
        contradiction_count = cursor.fetchone()['contradiction_count']
        
        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1]['count'])[0]
        
        summary = {
            'user_id': user_id,
            'date': date_str,
            'dominant_emotion': dominant_emotion,
            'dominant_emotion_cn': EMOTION_CONFIG['emotion_cn'].get(dominant_emotion, dominant_emotion),
            'emotion_distribution': emotion_counts,
            'total_records': total_records,
            'voice_records': voice_count,
            'contradiction_count': contradiction_count,
            'is_generated': True
        }
        
        return summary
    
    def compare_last_year(self, user_id, current_date=None):
        if current_date is None:
            current_date = date.today()
        
        try:
            last_year_date = current_date.replace(year=current_date.year - 1)
        except ValueError:
            last_year_date = current_date.replace(year=current_date.year - 1, day=28)
        
        current_summary = self.get_daily_summary(user_id, current_date)
        last_year_summary = self.get_daily_summary(user_id, last_year_date)
        
        current_records = self.get_records_by_date(user_id, current_date)
        last_year_records = self.get_records_by_date(user_id, last_year_date)
        
        return {
            'current_date': current_date.strftime('%Y-%m-%d'),
            'last_year_date': last_year_date.strftime('%Y-%m-%d'),
            'current_summary': current_summary,
            'last_year_summary': last_year_summary,
            'current_records': current_records,
            'last_year_records': last_year_records,
            'has_current_data': current_summary is not None and len(current_records) > 0,
            'has_last_year_data': last_year_summary is not None and len(last_year_records) > 0
        }
    
    def get_emotion_distribution(self, user_id, days=30):
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT date, emotion, COUNT(*) as cnt, AVG(confidence) as avg_conf
                FROM voice_emotion_records 
                WHERE user_id = ? AND date >= ?
                GROUP BY date, emotion
                ORDER BY date
            ''', (user_id, start_date.strftime('%Y-%m-%d')))
            
            distribution = defaultdict(lambda: defaultdict(dict))
            
            for row in cursor.fetchall():
                distribution[row['date']][row['emotion']] = {
                    'count': row['cnt'],
                    'avg_confidence': row['avg_conf']
                }
            
            return dict(distribution)
    
    def get_contradiction_statistics(self, user_id, days=30):
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN has_contradiction = 1 THEN 1 ELSE 0 END) as contradiction_count,
                    contradiction_pattern,
                    COUNT(DISTINCT date) as days_with_data
                FROM multimodal_snapshots 
                WHERE user_id = ? AND date >= ?
            ''', (user_id, start_date.strftime('%Y-%m-%d')))
            
            row = cursor.fetchone()
            
            return {
                'total_snapshots': row['total'],
                'contradiction_count': row['contradiction_count'],
                'contradiction_ratio': row['contradiction_count'] / row['total'] if row['total'] > 0 else 0,
                'days_with_data': row['days_with_data']
            }
    
    def _row_to_dict(self, row):
        if row is None:
            return None
        
        result = dict(row)
        
        json_fields = ['predictions_json', 'raw_features_json', 'llm_analysis_json', 'emotion_distribution_json']
        for field in json_fields:
            if field in result and result[field]:
                try:
                    result[field.replace('_json', '')] = json.loads(result[field])
                except:
                    pass
        
        return result



class CityRoamingDatabase(VoiceEmotionDatabase):
    def __init__(self, db_path=None):
        super().__init__(db_path)
        self._init_roaming_tables()
    
    def _init_roaming_tables(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS city_roaming_recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    session_id TEXT,
                    trigger_emotion TEXT NOT NULL,
                    trigger_confidence REAL,
                    trigger_reason TEXT,
                    recommendations_json TEXT NOT NULL,
                    weather_context_json TEXT,
                    emotion_context_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date TEXT,
                    hour INTEGER,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS recommendation_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    recommendation_id INTEGER,
                    spot_id TEXT NOT NULL,
                    feedback_type TEXT,
                    feedback_text TEXT,
                    rating INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    FOREIGN KEY (recommendation_id) REFERENCES city_roaming_recommendations(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS weather_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    location TEXT NOT NULL,
                    location_cn TEXT,
                    temperature REAL,
                    humidity REAL,
                    weather_type TEXT,
                    light_level TEXT,
                    wind_speed REAL,
                    visibility REAL,
                    feels_like REAL,
                    uv_index INTEGER,
                    mood_influence TEXT,
                    is_comfortable INTEGER DEFAULT 0,
                    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date TEXT,
                    hour INTEGER
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS spot_visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 0,
                    spot_id TEXT NOT NULL,
                    spot_name TEXT,
                    spot_name_cn TEXT,
                    visit_date TEXT,
                    visit_time TEXT,
                    mood_before TEXT,
                    mood_after TEXT,
                    rating INTEGER,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_roaming_date ON city_roaming_recommendations(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_roaming_user ON city_roaming_recommendations(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_weather_date ON weather_records(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_weather_location ON weather_records(location)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_visits_user ON spot_visits(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_visits_spot ON spot_visits(spot_id)')
            
            conn.commit()
    
    def insert_roaming_recommendation(self,
                                        user_id: int,
                                        trigger_emotion: str,
                                        trigger_confidence: float,
                                        trigger_reason: str,
                                        recommendations: Dict,
                                        weather_context: Optional[Dict] = None,
                                        emotion_context: Optional[Dict] = None,
                                        session_id: Optional[str] = None) -> int:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            now = datetime.now()
            
            cursor.execute('''
                INSERT INTO city_roaming_recommendations (
                    user_id, session_id, trigger_emotion, trigger_confidence,
                    trigger_reason, recommendations_json, weather_context_json,
                    emotion_context_json, created_at, date, hour
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                session_id,
                trigger_emotion,
                trigger_confidence,
                trigger_reason,
                json.dumps(recommendations),
                json.dumps(weather_context) if weather_context else None,
                json.dumps(emotion_context) if emotion_context else None,
                now.isoformat(),
                now.strftime('%Y-%m-%d'),
                now.hour
            ))
            
            record_id = cursor.lastrowid
            conn.commit()
            
            return record_id
    
    def insert_weather_record(self,
                               location: str,
                               location_cn: str,
                               weather_data: Dict) -> int:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            now = datetime.now()
            
            cursor.execute('''
                INSERT INTO weather_records (
                    location, location_cn, temperature, humidity, weather_type,
                    light_level, wind_speed, visibility, feels_like, uv_index,
                    mood_influence, is_comfortable, recorded_at, date, hour
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                location,
                location_cn,
                weather_data.get('temperature'),
                weather_data.get('humidity'),
                weather_data.get('weather_type'),
                weather_data.get('light_level'),
                weather_data.get('wind_speed'),
                weather_data.get('visibility'),
                weather_data.get('feels_like'),
                weather_data.get('uv_index'),
                weather_data.get('mood_influence'),
                1 if weather_data.get('is_comfortable') else 0,
                now.isoformat(),
                now.strftime('%Y-%m-%d'),
                now.hour
            ))
            
            record_id = cursor.lastrowid
            conn.commit()
            
            return record_id
    
    def insert_recommendation_feedback(self,
                                         user_id: int,
                                         recommendation_id: int,
                                         spot_id: str,
                                         feedback_type: str,
                                         feedback_text: Optional[str] = None,
                                         rating: Optional[int] = None) -> int:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO recommendation_feedback (
                    user_id, recommendation_id, spot_id, feedback_type,
                    feedback_text, rating, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                recommendation_id,
                spot_id,
                feedback_type,
                feedback_text,
                rating,
                datetime.now().isoformat()
            ))
            
            feedback_id = cursor.lastrowid
            conn.commit()
            
            return feedback_id
    
    def insert_spot_visit(self,
                           user_id: int,
                           spot_id: str,
                           spot_name: str,
                           spot_name_cn: str,
                           mood_before: Optional[str] = None,
                           mood_after: Optional[str] = None,
                           rating: Optional[int] = None,
                           notes: Optional[str] = None) -> int:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            now = datetime.now()
            
            cursor.execute('''
                INSERT INTO spot_visits (
                    user_id, spot_id, spot_name, spot_name_cn,
                    visit_date, visit_time, mood_before, mood_after,
                    rating, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                spot_id,
                spot_name,
                spot_name_cn,
                now.strftime('%Y-%m-%d'),
                now.strftime('%H:%M:%S'),
                mood_before,
                mood_after,
                rating,
                notes,
                now.isoformat()
            ))
            
            visit_id = cursor.lastrowid
            conn.commit()
            
            return visit_id
    
    def get_roaming_recommendations_by_date(self,
                                              user_id: int,
                                              target_date: date) -> List[Dict]:
        
        if isinstance(target_date, date):
            date_str = target_date.strftime('%Y-%m-%d')
        else:
            date_str = str(target_date)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM city_roaming_recommendations 
                WHERE user_id = ? AND date = ?
                ORDER BY created_at
            ''', (user_id, date_str))
            
            rows = cursor.fetchall()
            
            return [self._roaming_row_to_dict(row) for row in rows]
    
    def get_recent_roaming_recommendations(self,
                                             user_id: int,
                                             limit: int = 10) -> List[Dict]:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM city_roaming_recommendations 
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (user_id, limit))
            
            rows = cursor.fetchall()
            
            return [self._roaming_row_to_dict(row) for row in rows]
    
    def get_weather_stats(self,
                            location: str,
                            start_date: date,
                            end_date: date) -> Dict:
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    COUNT(*) as total_records,
                    AVG(temperature) as avg_temp,
                    MIN(temperature) as min_temp,
                    MAX(temperature) as max_temp,
                    AVG(humidity) as avg_humidity,
                    weather_type,
                    COUNT(*) as type_count
                FROM weather_records 
                WHERE location = ? AND date >= ? AND date <= ?
                GROUP BY weather_type
                ORDER BY type_count DESC
            ''', (location, start_str, end_str))
            
            rows = cursor.fetchall()
            
            if not rows:
                return {'total_records': 0}
            
            weather_distribution = {}
            for row in rows:
                weather_distribution[row['weather_type']] = row['type_count']
            
            first_row = rows[0]
            
            return {
                'total_records': first_row['total_records'],
                'avg_temperature': round(first_row['avg_temp'], 1) if first_row['avg_temp'] else None,
                'min_temperature': first_row['min_temp'],
                'max_temperature': first_row['max_temp'],
                'avg_humidity': round(first_row['avg_humidity'], 1) if first_row['avg_humidity'] else None,
                'weather_distribution': weather_distribution
            }
    
    def get_spot_visit_stats(self,
                               user_id: int,
                               spot_id: Optional[str] = None) -> Dict:
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if spot_id:
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_visits,
                        AVG(rating) as avg_rating,
                        mood_after,
                        COUNT(*) as mood_count
                    FROM spot_visits 
                    WHERE user_id = ? AND spot_id = ?
                    GROUP BY mood_after
                    ORDER BY mood_count DESC
                ''', (user_id, spot_id))
            else:
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_visits,
                        AVG(rating) as avg_rating,
                        spot_id,
                        spot_name_cn,
                        COUNT(*) as visit_count
                    FROM spot_visits 
                    WHERE user_id = ?
                    GROUP BY spot_id, spot_name_cn
                    ORDER BY visit_count DESC
                ''', (user_id,))
            
            rows = cursor.fetchall()
            
            if not rows:
                return {'total_visits': 0}
            
            first_row = rows[0]
            
            if spot_id:
                mood_distribution = {}
                for row in rows:
                    if row['mood_after']:
                        mood_distribution[row['mood_after']] = row['mood_count']
                
                return {
                    'total_visits': first_row['total_visits'],
                    'avg_rating': round(first_row['avg_rating'], 1) if first_row['avg_rating'] else None,
                    'mood_distribution': mood_distribution
                }
            else:
                spot_stats = []
                for row in rows:
                    spot_stats.append({
                        'spot_id': row['spot_id'],
                        'spot_name_cn': row['spot_name_cn'],
                        'visit_count': row['visit_count']
                    })
                
                return {
                    'total_visits': first_row['total_visits'],
                    'avg_rating': round(first_row['avg_rating'], 1) if first_row['avg_rating'] else None,
                    'spot_stats': spot_stats
                }
    
    def _roaming_row_to_dict(self, row) -> Dict:
        if row is None:
            return None
        
        result = dict(row)
        
        json_fields = ['recommendations_json', 'weather_context_json', 'emotion_context_json']
        for field in json_fields:
            if field in result and result[field]:
                try:
                    result[field.replace('_json', '')] = json.loads(result[field])
                except:
                    pass
        
        return result
