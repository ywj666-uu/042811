import sqlite3
import json
import os
from datetime import datetime, date
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict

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


from datetime import timedelta
