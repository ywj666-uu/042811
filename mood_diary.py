import sqlite3
import json
from datetime import datetime, date, timedelta
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
from config import (
    DATABASE_CONFIG, DIARY_CONFIG, MOOD_CHECKIN_CONFIG, EMOTION_CONFIG
)


class MoodDatabase:
    def __init__(self, config=None):
        self.config = config or DATABASE_CONFIG
        self.db_path = self.config['db_path']
        self._init_database()

    def _init_database(self):
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    display_name TEXT,
                    avatar TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP,
                    settings TEXT DEFAULT '{}'
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mood_diaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    date TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    mood_confidence REAL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ai_analysis TEXT,
                    tags TEXT DEFAULT '[]',
                    is_favorite INTEGER DEFAULT 0,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mood_checkins (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    date TEXT NOT NULL,
                    checkin_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    mood TEXT NOT NULL,
                    mood_confidence REAL DEFAULT 0,
                    note TEXT,
                    location TEXT,
                    weather TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS checkin_streaks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT,
                    current_streak INTEGER DEFAULT 1,
                    max_streak INTEGER DEFAULT 1,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS emotion_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    emotion TEXT NOT NULL,
                    confidence REAL DEFAULT 0,
                    predictions TEXT,
                    source TEXT DEFAULT 'camera',
                    session_id TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_diary_user ON mood_diaries(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_diary_date ON mood_diaries(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_checkin_user ON mood_checkins(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_checkin_date ON mood_checkins(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_user ON emotion_snapshots(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_time ON emotion_snapshots(timestamp)')
            
            conn.commit()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()


class MoodDiaryManager(MoodDatabase):
    def __init__(self, config=None):
        super().__init__(config)
        self.max_length = DIARY_CONFIG['max_diary_length']

    def save_diary(self, user_id, content, mood=None, date_str=None, tags=None, ai_analysis=None):
        if date_str is None:
            date_str = date.today().isoformat()
        
        if not content or not content.strip():
            return None, "日记内容不能为空"
        
        if len(content) > self.max_length:
            return None, f"日记内容不能超过{self.max_length}字"
        
        if mood is None:
            mood = DIARY_CONFIG['default_mood']
        
        tags_json = json.dumps(tags or [])
        ai_analysis_json = json.dumps(ai_analysis) if ai_analysis else None
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id FROM mood_diaries 
                WHERE user_id = ? AND date = ?
            ''', (user_id, date_str))
            
            existing = cursor.fetchone()
            
            if existing:
                cursor.execute('''
                    UPDATE mood_diaries 
                    SET content = ?, mood = ?, updated_at = CURRENT_TIMESTAMP,
                        ai_analysis = ?, tags = ?
                    WHERE id = ?
                ''', (content, mood, ai_analysis_json, tags_json, existing['id']))
                diary_id = existing['id']
            else:
                cursor.execute('''
                    INSERT INTO mood_diaries 
                    (user_id, date, content, mood, ai_analysis, tags)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (user_id, date_str, content, mood, ai_analysis_json, tags_json))
                diary_id = cursor.lastrowid
            
            conn.commit()
            
            return diary_id, None

    def get_diary(self, user_id, date_str=None, diary_id=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if diary_id:
                cursor.execute('''
                    SELECT * FROM mood_diaries WHERE user_id = ? AND id = ?
                ''', (user_id, diary_id))
            elif date_str:
                cursor.execute('''
                    SELECT * FROM mood_diaries WHERE user_id = ? AND date = ?
                ''', (user_id, date_str))
            else:
                return None
            
            row = cursor.fetchone()
            
            if row:
                return self._row_to_diary_dict(row)
            
            return None

    def get_diaries(self, user_id, start_date=None, end_date=None, limit=30):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT * FROM mood_diaries 
                WHERE user_id = ?
            '''
            params = [user_id]
            
            if start_date:
                query += ' AND date >= ?'
                params.append(start_date)
            
            if end_date:
                query += ' AND date <= ?'
                params.append(end_date)
            
            query += ' ORDER BY date DESC LIMIT ?'
            params.append(limit)
            
            cursor.execute(query, params)
            
            diaries = []
            for row in cursor.fetchall():
                diaries.append(self._row_to_diary_dict(row))
            
            return diaries

    def update_diary(self, user_id, diary_id, **kwargs):
        allowed_fields = ['content', 'mood', 'ai_analysis', 'tags', 'is_favorite']
        
        update_fields = []
        values = []
        
        for key, value in kwargs.items():
            if key in allowed_fields:
                if key == 'tags':
                    value = json.dumps(value)
                elif key == 'ai_analysis':
                    value = json.dumps(value) if value else None
                
                update_fields.append(f'{key} = ?')
                values.append(value)
        
        if not update_fields:
            return False
        
        update_fields.append('updated_at = CURRENT_TIMESTAMP')
        
        values.extend([user_id, diary_id])
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f'''
                UPDATE mood_diaries 
                SET {', '.join(update_fields)}
                WHERE user_id = ? AND id = ?
            ''', values)
            conn.commit()
            return cursor.rowcount > 0

    def delete_diary(self, user_id, diary_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                DELETE FROM mood_diaries WHERE user_id = ? AND id = ?
            ''', (user_id, diary_id))
            conn.commit()
            return cursor.rowcount > 0

    def get_diary_statistics(self, user_id, days=30):
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT mood, COUNT(*) as cnt, AVG(mood_confidence) as avg_conf
                FROM mood_diaries 
                WHERE user_id = ? AND date >= ?
                GROUP BY mood
            ''', (user_id, start_date.isoformat()))
            
            mood_stats = {}
            for row in cursor.fetchall():
                mood_stats[row['mood']] = {
                    'count': row['cnt'],
                    'avg_confidence': row['avg_conf'] or 0
                }
            
            cursor.execute('''
                SELECT COUNT(*) as total, 
                       SUM(CASE WHEN is_favorite = 1 THEN 1 ELSE 0 END) as favorites
                FROM mood_diaries 
                WHERE user_id = ? AND date >= ?
            ''', (user_id, start_date.isoformat()))
            
            row = cursor.fetchone()
            
            return {
                'period_days': days,
                'start_date': start_date.isoformat(),
                'end_date': end_date.isoformat(),
                'total_diaries': row['total'] or 0,
                'favorite_count': row['favorites'] or 0,
                'mood_distribution': mood_stats
            }

    def _row_to_diary_dict(self, row):
        return {
            'id': row['id'],
            'user_id': row['user_id'],
            'date': row['date'],
            'content': row['content'],
            'mood': row['mood'],
            'mood_cn': EMOTION_CONFIG['emotion_cn'].get(row['mood'], row['mood']),
            'mood_emoji': EMOTION_CONFIG['emotion_emojis'].get(row['mood'], '😐'),
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
            'ai_analysis': json.loads(row['ai_analysis']) if row['ai_analysis'] else None,
            'tags': json.loads(row['tags']) if row['tags'] else [],
            'is_favorite': bool(row['is_favorite'])
        }


class CheckinManager(MoodDatabase):
    def __init__(self, config=None):
        super().__init__(config)
        self.checkin_hours = MOOD_CHECKIN_CONFIG['checkin_hours']

    def checkin(self, user_id, mood, note=None, location=None, weather=None):
        today = date.today().isoformat()
        now = datetime.now()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO mood_checkins 
                (user_id, date, mood, note, location, weather)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (user_id, today, mood, note, location, weather))
            
            checkin_id = cursor.lastrowid
            
            self._update_streak(conn, user_id, today)
            
            conn.commit()
            
            return checkin_id

    def _update_streak(self, conn, user_id, today):
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM checkin_streaks 
            WHERE user_id = ? AND end_date IS NULL
            ORDER BY start_date DESC LIMIT 1
        ''', (user_id,))
        
        current_streak = cursor.fetchone()
        
        today_date = date.fromisoformat(today)
        yesterday = (today_date - timedelta(days=1)).isoformat()
        
        if current_streak:
            cursor.execute('''
                SELECT DISTINCT date FROM mood_checkins 
                WHERE user_id = ? AND date = ?
            ''', (user_id, yesterday))
            
            checked_in_yesterday = cursor.fetchone() is not None
            
            if checked_in_yesterday or current_streak['start_date'] == today:
                new_streak = current_streak['current_streak'] + 1
                max_streak = max(current_streak['max_streak'], new_streak)
                
                cursor.execute('''
                    UPDATE checkin_streaks 
                    SET current_streak = ?, max_streak = ?
                    WHERE id = ?
                ''', (new_streak, max_streak, current_streak['id']))
            else:
                cursor.execute('''
                    UPDATE checkin_streaks 
                    SET end_date = ?
                    WHERE id = ?
                ''', (yesterday, current_streak['id']))
                
                cursor.execute('''
                    INSERT INTO checkin_streaks 
                    (user_id, start_date, current_streak, max_streak)
                    VALUES (?, ?, 1, 1)
                ''', (user_id, today))
        else:
            cursor.execute('''
                INSERT INTO checkin_streaks 
                (user_id, start_date, current_streak, max_streak)
                VALUES (?, ?, 1, 1)
            ''', (user_id, today))

    def get_today_checkin(self, user_id):
        today = date.today().isoformat()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM mood_checkins 
                WHERE user_id = ? AND date = ?
                ORDER BY checkin_time DESC LIMIT 1
            ''', (user_id, today))
            
            row = cursor.fetchone()
            return self._row_to_checkin_dict(row) if row else None

    def get_checkin_history(self, user_id, days=30):
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM mood_checkins 
                WHERE user_id = ? AND date >= ?
                ORDER BY checkin_time DESC
            ''', (user_id, start_date.isoformat()))
            
            checkins = []
            for row in cursor.fetchall():
                checkins.append(self._row_to_checkin_dict(row))
            
            return checkins

    def get_streak_info(self, user_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM checkin_streaks 
                WHERE user_id = ? 
                ORDER BY start_date DESC
            ''', (user_id,))
            
            streaks = cursor.fetchall()
            
            if not streaks:
                return {
                    'current_streak': 0,
                    'max_streak': 0,
                    'total_checkins': 0,
                    'active_streak': False
                }
            
            current_streak = 0
            max_streak = 0
            active_streak = False
            
            today = date.today().isoformat()
            yesterday = (date.today() - timedelta(days=1)).isoformat()
            
            for streak in streaks:
                if streak['max_streak'] > max_streak:
                    max_streak = streak['max_streak']
                
                if streak['end_date'] is None:
                    current_streak = streak['current_streak']
                    active_streak = True
                elif streak['end_date'] == yesterday or streak['end_date'] == today:
                    if streak['current_streak'] > current_streak:
                        current_streak = streak['current_streak']
            
            cursor.execute('''
                SELECT COUNT(*) as total FROM mood_checkins WHERE user_id = ?
            ''', (user_id,))
            total = cursor.fetchone()['total']
            
            return {
                'current_streak': current_streak,
                'max_streak': max_streak,
                'total_checkins': total,
                'active_streak': active_streak
            }

    def get_checkin_statistics(self, user_id, days=30):
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT mood, COUNT(*) as cnt, 
                       strftime('%Y-%m-%d', checkin_time) as checkin_date
                FROM mood_checkins 
                WHERE user_id = ? AND date >= ?
                GROUP BY checkin_date, mood
                ORDER BY checkin_date
            ''', (user_id, start_date.isoformat()))
            
            daily_data = defaultdict(lambda: defaultdict(int))
            for row in cursor.fetchall():
                daily_data[row['checkin_date']][row['mood']] = row['cnt']
            
            cursor.execute('''
                SELECT mood, COUNT(*) as cnt
                FROM mood_checkins 
                WHERE user_id = ? AND date >= ?
                GROUP BY mood
            ''', (user_id, start_date.isoformat()))
            
            mood_distribution = {}
            total = 0
            for row in cursor.fetchall():
                mood_distribution[row['mood']] = row['cnt']
                total += row['cnt']
            
            for mood in mood_distribution:
                mood_distribution[mood] = {
                    'count': mood_distribution[mood],
                    'percentage': (mood_distribution[mood] / total * 100) if total > 0 else 0
                }
            
            streak_info = self.get_streak_info(user_id)
            
            return {
                'period_days': days,
                'start_date': start_date.isoformat(),
                'end_date': end_date.isoformat(),
                'total_checkins': total,
                'mood_distribution': mood_distribution,
                'daily_data': dict(daily_data),
                'streak_info': streak_info
            }

    def _row_to_checkin_dict(self, row):
        if row is None:
            return None
        
        return {
            'id': row['id'],
            'user_id': row['user_id'],
            'date': row['date'],
            'checkin_time': row['checkin_time'],
            'mood': row['mood'],
            'mood_cn': EMOTION_CONFIG['emotion_cn'].get(row['mood'], row['mood']),
            'mood_emoji': EMOTION_CONFIG['emotion_emojis'].get(row['mood'], '😐'),
            'note': row['note'],
            'location': row['location'],
            'weather': row['weather']
        }


class EmotionSnapshotManager(MoodDatabase):
    def save_snapshot(self, user_id, emotion_data, source='camera', session_id=None):
        if emotion_data is None:
            return None
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO emotion_snapshots 
                (user_id, emotion, confidence, predictions, source, session_id)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                emotion_data['emotion'],
                emotion_data.get('confidence', 0),
                json.dumps(emotion_data.get('predictions', {})),
                source,
                session_id
            ))
            
            snapshot_id = cursor.lastrowid
            conn.commit()
            
            return snapshot_id

    def get_recent_snapshots(self, user_id, limit=50):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM emotion_snapshots 
                WHERE user_id = ?
                ORDER BY timestamp DESC LIMIT ?
            ''', (user_id, limit))
            
            snapshots = []
            for row in cursor.fetchall():
                snapshots.append(self._row_to_snapshot_dict(row))
            
            return snapshots

    def get_snapshot_statistics(self, user_id, hours=24):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            time_threshold = datetime.now() - timedelta(hours=hours)
            
            cursor.execute('''
                SELECT emotion, COUNT(*) as cnt, AVG(confidence) as avg_conf
                FROM emotion_snapshots 
                WHERE user_id = ? AND timestamp >= ?
                GROUP BY emotion
            ''', (user_id, time_threshold))
            
            stats = {}
            total = 0
            for row in cursor.fetchall():
                stats[row['emotion']] = {
                    'count': row['cnt'],
                    'avg_confidence': row['avg_conf'] or 0
                }
                total += row['cnt']
            
            for emotion in stats:
                stats[emotion]['percentage'] = (stats[emotion]['count'] / total * 100) if total > 0 else 0
            
            cursor.execute('''
                SELECT COUNT(*) as total FROM emotion_snapshots 
                WHERE user_id = ? AND timestamp >= ?
            ''', (user_id, time_threshold))
            
            total_count = cursor.fetchone()['total']
            
            return {
                'period_hours': hours,
                'total_snapshots': total_count,
                'emotion_distribution': stats
            }

    def _row_to_snapshot_dict(self, row):
        return {
            'id': row['id'],
            'user_id': row['user_id'],
            'timestamp': row['timestamp'],
            'emotion': row['emotion'],
            'emotion_cn': EMOTION_CONFIG['emotion_cn'].get(row['emotion'], row['emotion']),
            'emotion_emoji': EMOTION_CONFIG['emotion_emojis'].get(row['emotion'], '😐'),
            'confidence': row['confidence'],
            'predictions': json.loads(row['predictions']) if row['predictions'] else {},
            'source': row['source'],
            'session_id': row['session_id']
        }
