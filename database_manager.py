import sqlite3
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager
from config import DATABASE_CONFIG, EMOTION_CONFIG


class DatabaseManager:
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
                    email TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP,
                    preferences TEXT DEFAULT '{}'
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS emotion_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    predictions TEXT NOT NULL,
                    face_position TEXT,
                    session_id TEXT,
                    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    lighting_condition TEXT,
                    face_angle TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    end_time TIMESTAMP,
                    total_frames INTEGER DEFAULT 0,
                    emotions_summary TEXT DEFAULT '{}',
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_emotion_user ON emotion_records(user_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_emotion_time ON emotion_records(recorded_at)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_emotion_type ON emotion_records(emotion)')
            
            conn.commit()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()


class UserManager(DatabaseManager):
    def create_user(self, username, password, display_name=None, email=None, preferences=None):
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                password_hash = self._hash_password(password)
                preferences_json = json.dumps(preferences or {})
                
                cursor.execute('''
                    INSERT INTO users (username, password_hash, display_name, email, preferences)
                    VALUES (?, ?, ?, ?, ?)
                ''', (username, password_hash, display_name or username, email, preferences_json))
                
                user_id = cursor.lastrowid
                conn.commit()
                
                return {
                    'id': user_id,
                    'username': username,
                    'display_name': display_name or username,
                    'email': email
                }
        except sqlite3.IntegrityError:
            return None

    def authenticate_user(self, username, password):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            password_hash = self._hash_password(password)
            
            cursor.execute('''
                SELECT id, username, display_name, email, preferences
                FROM users
                WHERE username = ? AND password_hash = ?
            ''', (username, password_hash))
            
            user = cursor.fetchone()
            
            if user:
                cursor.execute('''
                    UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?
                ''', (user['id'],))
                conn.commit()
                
                return {
                    'id': user['id'],
                    'username': user['username'],
                    'display_name': user['display_name'],
                    'email': user['email'],
                    'preferences': json.loads(user['preferences'])
                }
            
            return None

    def get_user_by_id(self, user_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, username, display_name, email, preferences, created_at, last_login
                FROM users WHERE id = ?
            ''', (user_id,))
            
            user = cursor.fetchone()
            
            if user:
                return {
                    'id': user['id'],
                    'username': user['username'],
                    'display_name': user['display_name'],
                    'email': user['email'],
                    'preferences': json.loads(user['preferences']),
                    'created_at': user['created_at'],
                    'last_login': user['last_login']
                }
            
            return None

    def update_user(self, user_id, **kwargs):
        allowed_fields = ['display_name', 'email', 'preferences']
        update_fields = {}
        
        for key, value in kwargs.items():
            if key in allowed_fields:
                if key == 'preferences':
                    update_fields[key] = json.dumps(value)
                else:
                    update_fields[key] = value
        
        if not update_fields:
            return False
        
        set_clause = ', '.join([f'{k} = ?' for k in update_fields.keys()])
        values = list(update_fields.values()) + [user_id]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f'UPDATE users SET {set_clause} WHERE id = ?', values)
            conn.commit()
            return cursor.rowcount > 0

    def change_password(self, user_id, old_password, new_password):
        old_hash = self._hash_password(old_password)
        new_hash = self._hash_password(new_password)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT id FROM users WHERE id = ? AND password_hash = ?', (user_id, old_hash))
            if cursor.fetchone():
                cursor.execute('UPDATE users SET password_hash = ? WHERE id = ?', (new_hash, user_id))
                conn.commit()
                return True
            
            return False

    def list_users(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, username, display_name, email, created_at FROM users ORDER BY created_at DESC')
            
            users = []
            for row in cursor.fetchall():
                users.append({
                    'id': row['id'],
                    'username': row['username'],
                    'display_name': row['display_name'],
                    'email': row['email'],
                    'created_at': row['created_at']
                })
            
            return users


class EmotionDataManager(DatabaseManager):
    def __init__(self, config=None):
        super().__init__(config)
        self.emotions = EMOTION_CONFIG['emotions']
        self.current_session = None

    def start_session(self, user_id):
        import uuid
        
        session_id = str(uuid.uuid4())
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO sessions (id, user_id)
                VALUES (?, ?)
            ''', (session_id, user_id))
            conn.commit()
        
        self.current_session = session_id
        return session_id

    def end_session(self, session_id=None):
        sid = session_id or self.current_session
        if not sid:
            return False
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT COUNT(*) as count FROM emotion_records WHERE session_id = ?
            ''', (sid,))
            total_frames = cursor.fetchone()['count']
            
            cursor.execute('''
                SELECT emotion, COUNT(*) as cnt
                FROM emotion_records
                WHERE session_id = ?
                GROUP BY emotion
            ''', (sid,))
            
            emotions_summary = {}
            for row in cursor.fetchall():
                emotions_summary[row['emotion']] = row['cnt']
            
            cursor.execute('''
                UPDATE sessions
                SET end_time = CURRENT_TIMESTAMP,
                    total_frames = ?,
                    emotions_summary = ?
                WHERE id = ?
            ''', (total_frames, json.dumps(emotions_summary), sid))
            
            conn.commit()
        
        if self.current_session == sid:
            self.current_session = None
        
        return True

    def record_emotion(self, user_id, emotion_data, session_id=None, lighting_condition=None, face_angle=None):
        sid = session_id or self.current_session
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO emotion_records 
                (user_id, emotion, confidence, predictions, face_position, 
                 session_id, lighting_condition, face_angle)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id,
                emotion_data['emotion'],
                emotion_data['confidence'],
                json.dumps(emotion_data.get('predictions', {})),
                json.dumps(emotion_data.get('position', {})),
                sid,
                lighting_condition,
                face_angle
            ))
            
            record_id = cursor.lastrowid
            conn.commit()
            
            return record_id

    def get_user_emotions(self, user_id, start_time=None, end_time=None, limit=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT id, user_id, emotion, confidence, predictions, 
                       face_position, session_id, recorded_at, 
                       lighting_condition, face_angle
                FROM emotion_records
                WHERE user_id = ?
            '''
            params = [user_id]
            
            if start_time:
                query += ' AND recorded_at >= ?'
                params.append(start_time)
            
            if end_time:
                query += ' AND recorded_at <= ?'
                params.append(end_time)
            
            query += ' ORDER BY recorded_at DESC'
            
            if limit:
                query += ' LIMIT ?'
                params.append(limit)
            
            cursor.execute(query, params)
            
            records = []
            for row in cursor.fetchall():
                records.append({
                    'id': row['id'],
                    'user_id': row['user_id'],
                    'emotion': row['emotion'],
                    'confidence': row['confidence'],
                    'predictions': json.loads(row['predictions']),
                    'face_position': json.loads(row['face_position']),
                    'session_id': row['session_id'],
                    'recorded_at': row['recorded_at'],
                    'lighting_condition': row['lighting_condition'],
                    'face_angle': row['face_angle']
                })
            
            return records

    def get_emotion_statistics(self, user_id, start_time=None, end_time=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT emotion, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM emotion_records
                WHERE user_id = ?
            '''
            params = [user_id]
            
            if start_time:
                query += ' AND recorded_at >= ?'
                params.append(start_time)
            
            if end_time:
                query += ' AND recorded_at <= ?'
                params.append(end_time)
            
            query += ' GROUP BY emotion'
            
            cursor.execute(query, params)
            
            stats = {}
            total = 0
            
            for row in cursor.fetchall():
                stats[row['emotion']] = {
                    'count': row['count'],
                    'avg_confidence': row['avg_confidence']
                }
                total += row['count']
            
            for emotion in stats:
                stats[emotion]['percentage'] = (stats[emotion]['count'] / total * 100) if total > 0 else 0
            
            return {
                'statistics': stats,
                'total_records': total,
                'time_range': {
                    'start': start_time,
                    'end': end_time
                }
            }

    def get_user_sessions(self, user_id, limit=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT id, user_id, start_time, end_time, total_frames, emotions_summary
                FROM sessions
                WHERE user_id = ?
                ORDER BY start_time DESC
            '''
            params = [user_id]
            
            if limit:
                query += ' LIMIT ?'
                params.append(limit)
            
            cursor.execute(query, params)
            
            sessions = []
            for row in cursor.fetchall():
                sessions.append({
                    'id': row['id'],
                    'user_id': row['user_id'],
                    'start_time': row['start_time'],
                    'end_time': row['end_time'],
                    'total_frames': row['total_frames'],
                    'emotions_summary': json.loads(row['emotions_summary'])
                })
            
            return sessions

    def get_trend_analysis(self, user_id, days=7):
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    date(recorded_at) as record_date,
                    emotion,
                    COUNT(*) as count
                FROM emotion_records
                WHERE user_id = ? AND recorded_at >= ?
                GROUP BY date(recorded_at), emotion
                ORDER BY record_date
            ''', (user_id, start_time))
            
            daily_data = {}
            for row in cursor.fetchall():
                date_str = row['record_date']
                if date_str not in daily_data:
                    daily_data[date_str] = {emotion: 0 for emotion in self.emotions}
                daily_data[date_str][row['emotion']] = row['count']
            
            return {
                'user_id': user_id,
                'days_analyzed': days,
                'start_date': start_time.strftime('%Y-%m-%d'),
                'end_date': end_time.strftime('%Y-%m-%d'),
                'daily_data': daily_data
            }
