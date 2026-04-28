import sys
import cv2
import numpy as np
from datetime import datetime, date
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QTextEdit, QTabWidget,
    QGroupBox, QFormLayout, QMessageBox, QSplitter, QFrame, QScrollArea,
    QGridLayout, QDialog, QDialogButtonBox, QSpinBox, QDateEdit,
    QCheckBox, QProgressBar, QStatusBar, QListWidget, QListWidgetItem,
    QStackedWidget, QSizePolicy, QSpacerItem
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QDate, QSize
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QPalette, QColor, QLinearGradient,
    QPainter, QPen, QBrush, QRadialGradient
)

from config import (
    GUI_CONFIG, EMOTION_CONFIG, LLM_API_CONFIG, APP_CONFIG
)


class RoundedFrame(QFrame):
    def __init__(self, parent=None, bg_color=None, border_radius=15):
        super().__init__(parent)
        self.bg_color = bg_color or QColor('#FFFFFF')
        self.border_radius = border_radius
        self.setAutoFillBackground(False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        painter.setBrush(QBrush(self.bg_color))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, self.width(), self.height(), 
                                 self.border_radius, self.border_radius)
        
        super().paintEvent(event)


class EmotionCircleWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(150, 150)
        self.current_emotion = 'neutral'
        self.confidence = 0
        self.animation_offset = 0
        
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self._update_animation)
        self.animation_timer.start(50)

    def set_emotion(self, emotion, confidence):
        self.current_emotion = emotion
        self.confidence = confidence
        self.update()

    def _update_animation(self):
        self.animation_offset = (self.animation_offset + 1) % 360
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        center_x = self.width() // 2
        center_y = self.height() // 2
        radius = 60
        
        pulse_radius = radius + 5 + np.sin(np.radians(self.animation_offset)) * 3
        
        color_hex = EMOTION_CONFIG['emotion_colors'].get(self.current_emotion, '#A9A9A9')
        color = QColor(color_hex)
        
        gradient = QRadialGradient(center_x, center_y, pulse_radius + 10)
        gradient.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 80))
        gradient.setColorAt(0.7, QColor(color.red(), color.green(), color.blue(), 30))
        gradient.setColorAt(1, QColor(255, 255, 255, 0))
        
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center_x - pulse_radius - 10, center_y - pulse_radius - 10,
                            (pulse_radius + 10) * 2, (pulse_radius + 10) * 2)
        
        painter.setBrush(QBrush(color))
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 100), 3))
        painter.drawEllipse(center_x - radius, center_y - radius, radius * 2, radius * 2)
        
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(Qt.white))
        painter.drawEllipse(center_x - radius + 5, center_y - radius + 5, 
                            (radius - 5) * 2, (radius - 5) * 2)
        
        font = QFont('Segoe UI Emoji', 36)
        painter.setFont(font)
        painter.setPen(QPen(color, 2))
        
        emoji = EMOTION_CONFIG['emotion_emojis'].get(self.current_emotion, '😐')
        painter.drawText(self.rect(), Qt.AlignCenter, emoji)
        
        if self.confidence > 0:
            font = QFont('Microsoft YaHei', 10)
            painter.setFont(font)
            painter.setPen(QPen(QColor('#666666'), 1))
            confidence_text = f'{self.confidence:.0f}%'
            painter.drawText(center_x - 30, center_y + radius + 20, 60, 20, 
                            Qt.AlignCenter, confidence_text)


class ChatBubble(QFrame):
    def __init__(self, text, is_user=False, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        
        if is_user:
            layout.addStretch()
        
        bubble = QLabel(text)
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setMinimumWidth(100)
        bubble.setMaximumWidth(400)
        bubble.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        
        if is_user:
            bubble.setStyleSheet('''
                QLabel {
                    background-color: #FF6B6B;
                    color: white;
                    border-radius: 15px;
                    padding: 12px 18px;
                    font-size: 14px;
                }
            ''')
        else:
            bubble.setStyleSheet('''
                QLabel {
                    background-color: #FFFFFF;
                    color: #333333;
                    border-radius: 15px;
                    padding: 12px 18px;
                    font-size: 14px;
                    border: 1px solid #E0E0E0;
                }
            ''')
        
        if not is_user:
            avatar = QLabel('🤖')
            avatar.setFont(QFont('Segoe UI Emoji', 20))
            avatar.setFixedSize(40, 40)
            avatar.setStyleSheet('''
                QLabel {
                    background-color: #FFF5F5;
                    border-radius: 20px;
                    qproperty-alignment: AlignCenter;
                }
            ''')
            layout.addWidget(avatar)
        
        layout.addWidget(bubble)
        
        if is_user:
            avatar = QLabel('👤')
            avatar.setFont(QFont('Segoe UI Emoji', 20))
            avatar.setFixedSize(40, 40)
            avatar.setStyleSheet('''
                QLabel {
                    background-color: #FFE0E0;
                    border-radius: 20px;
                    qproperty-alignment: AlignCenter;
                }
            ''')
            layout.addWidget(avatar)


class MoodSelectorWidget(QWidget):
    mood_selected = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        label = QLabel('今天的心情是？')
        label.setFont(QFont('Microsoft YaHei', 14))
        label.setAlignment(Qt.AlignCenter)
        layout.addWidget(label)
        
        mood_layout = QHBoxLayout()
        
        for emotion in EMOTION_CONFIG['emotions']:
            btn = QPushButton()
            emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
            cn_name = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
            
            btn.setText(f'{emoji}\n{cn_name}')
            btn.setFont(QFont('Microsoft YaHei', 11))
            btn.setFixedSize(80, 80)
            btn.setCursor(Qt.PointingHandCursor)
            
            color_hex = EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')
            btn.setStyleSheet(f'''
                QPushButton {{
                    background-color: white;
                    border: 2px solid {color_hex};
                    border-radius: 40px;
                    color: {color_hex};
                }}
                QPushButton:hover {{
                    background-color: {color_hex};
                    color: white;
                }}
                QPushButton:pressed {{
                    background-color: {color_hex};
                    color: white;
                }}
            ''')
            
            btn.clicked.connect(lambda checked, e=emotion: self._on_mood_selected(e))
            mood_layout.addWidget(btn)
        
        layout.addLayout(mood_layout)
    
    def _on_mood_selected(self, emotion):
        self.mood_selected.emit(emotion)


class VideoThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    emotion_detected = pyqtSignal(dict)
    
    def __init__(self, camera_capture, emotion_detector):
        super().__init__()
        self.camera_capture = camera_capture
        self.emotion_detector = emotion_detector
        self.is_running = False
        
    def run(self):
        self.is_running = True
        while self.is_running:
            frame = self.camera_capture.get_frame()
            if frame is not None:
                emotion_data, all_results = self.emotion_detector.detect_emotion(frame)
                
                if emotion_data:
                    self.emotion_detected.emit(emotion_data)
                    
                    frame_with_overlay = self.emotion_detector.draw_emotion_overlay(
                        frame, all_results
                    )
                    self.frame_ready.emit(frame_with_overlay)
                else:
                    self.frame_ready.emit(frame)
                
            self.msleep(100)
    
    def stop(self):
        self.is_running = False
        self.wait()


class LoginDialog(QDialog):
    def __init__(self, user_manager, parent=None):
        super().__init__(parent)
        self.user_manager = user_manager
        self.current_user = None
        self.setWindowTitle(f'{APP_CONFIG["name"]} - 登录')
        self.setMinimumWidth(450)
        self._init_ui()

    def _init_ui(self):
        self.setStyleSheet('''
            QDialog {
                background-color: #FFF5F5;
            }
            QLabel {
                color: #333333;
                font-family: Microsoft YaHei;
            }
            QLineEdit {
                padding: 12px;
                border: 2px solid #FFCCCC;
                border-radius: 8px;
                background-color: white;
                font-size: 14px;
                font-family: Microsoft YaHei;
            }
            QLineEdit:focus {
                border-color: #FF6B6B;
            }
            QPushButton {
                padding: 12px 24px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: bold;
                font-family: Microsoft YaHei;
            }
            QPushButton#primaryBtn {
                background-color: #FF6B6B;
                color: white;
                border: none;
            }
            QPushButton#primaryBtn:hover {
                background-color: #FF5252;
            }
            QPushButton#secondaryBtn {
                background-color: white;
                color: #FF6B6B;
                border: 2px solid #FF6B6B;
            }
            QPushButton#secondaryBtn:hover {
                background-color: #FFF5F5;
            }
            QTabWidget::pane {
                border: none;
                background-color: white;
                border-radius: 10px;
            }
            QTabBar::tab {
                background-color: #FFE0E0;
                color: #FF6B6B;
                padding: 10px 30px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                font-size: 14px;
                font-family: Microsoft YaHei;
            }
            QTabBar::tab:selected {
                background-color: #FF6B6B;
                color: white;
            }
        ''')
        
        layout = QVBoxLayout(self)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 30, 30, 30)
        
        title_layout = QVBoxLayout()
        
        emoji_label = QLabel('💕')
        emoji_label.setFont(QFont('Segoe UI Emoji', 48))
        emoji_label.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(emoji_label)
        
        title_label = QLabel(APP_CONFIG['name'])
        title_label.setFont(QFont('Microsoft YaHei', 20, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet('color: #FF6B6B;')
        title_layout.addWidget(title_label)
        
        subtitle_label = QLabel(APP_CONFIG['description'])
        subtitle_label.setFont(QFont('Microsoft YaHei', 11))
        subtitle_label.setAlignment(Qt.AlignCenter)
        subtitle_label.setStyleSheet('color: #999999;')
        title_layout.addWidget(subtitle_label)
        
        layout.addLayout(title_layout)
        
        self.tab_widget = QTabWidget()
        
        login_widget = QWidget()
        login_layout = QFormLayout(login_widget)
        login_layout.setSpacing(15)
        login_layout.setContentsMargins(20, 20, 20, 20)
        
        self.login_username = QLineEdit()
        self.login_username.setPlaceholderText('请输入用户名')
        login_layout.addRow('用户名:', self.login_username)
        
        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.Password)
        self.login_password.setPlaceholderText('请输入密码')
        login_layout.addRow('密码:', self.login_password)
        
        login_btn = QPushButton('登录')
        login_btn.setObjectName('primaryBtn')
        login_btn.clicked.connect(self._handle_login)
        login_layout.addRow(login_btn)
        
        self.tab_widget.addTab(login_widget, '  登录  ')
        
        register_widget = QWidget()
        register_layout = QFormLayout(register_widget)
        register_layout.setSpacing(15)
        register_layout.setContentsMargins(20, 20, 20, 20)
        
        self.reg_username = QLineEdit()
        self.reg_username.setPlaceholderText('请输入用户名')
        register_layout.addRow('用户名:', self.reg_username)
        
        self.reg_display_name = QLineEdit()
        self.reg_display_name.setPlaceholderText('请输入昵称（可选）')
        register_layout.addRow('昵称:', self.reg_display_name)
        
        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.Password)
        self.reg_password.setPlaceholderText('请输入密码（至少6位）')
        register_layout.addRow('密码:', self.reg_password)
        
        self.reg_confirm_password = QLineEdit()
        self.reg_confirm_password.setEchoMode(QLineEdit.Password)
        self.reg_confirm_password.setPlaceholderText('请再次输入密码')
        register_layout.addRow('确认密码:', self.reg_confirm_password)
        
        register_btn = QPushButton('注册')
        register_btn.setObjectName('primaryBtn')
        register_btn.clicked.connect(self._handle_register)
        register_layout.addRow(register_btn)
        
        self.tab_widget.addTab(register_widget, '  注册  ')
        
        layout.addWidget(self.tab_widget)
        
        guest_layout = QHBoxLayout()
        guest_layout.addStretch()
        
        guest_btn = QPushButton('游客模式体验')
        guest_btn.setObjectName('secondaryBtn')
        guest_btn.clicked.connect(self._handle_guest)
        guest_layout.addWidget(guest_btn)
        
        guest_layout.addStretch()
        layout.addLayout(guest_layout)

    def _handle_login(self):
        username = self.login_username.text().strip()
        password = self.login_password.text()
        
        if not username or not password:
            QMessageBox.warning(self, '提示', '请输入用户名和密码')
            return
        
        user = self.user_manager.authenticate_user(username, password)
        
        if user:
            self.current_user = user
            self.accept()
        else:
            QMessageBox.warning(self, '错误', '用户名或密码错误')

    def _handle_register(self):
        username = self.reg_username.text().strip()
        display_name = self.reg_display_name.text().strip()
        password = self.reg_password.text()
        confirm_password = self.reg_confirm_password.text()
        
        if not username or not password or not confirm_password:
            QMessageBox.warning(self, '提示', '请填写必要信息')
            return
        
        if password != confirm_password:
            QMessageBox.warning(self, '提示', '两次输入的密码不一致')
            return
        
        if len(password) < 6:
            QMessageBox.warning(self, '提示', '密码长度至少6位')
            return
        
        user = self.user_manager.create_user(
            username=username,
            password=password,
            display_name=display_name or username
        )
        
        if user:
            QMessageBox.information(self, '成功', '注册成功！请登录')
            self.tab_widget.setCurrentIndex(0)
            self.login_username.setText(username)
        else:
            QMessageBox.warning(self, '错误', '用户名已存在')

    def _handle_guest(self):
        self.current_user = {
            'id': 0,
            'username': 'guest',
            'display_name': '游客',
            'is_guest': True
        }
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self, user, components, parent=None):
        super().__init__(parent)
        
        self.current_user = user
        self.components = components
        
        self.emotion_detector = components.get('emotion_detector')
        self.camera_capture = components.get('camera_capture')
        self.multimodal = components.get('multimodal')
        self.mood_companion = components.get('mood_companion')
        self.llm_client = components.get('llm_client')
        self.diary_manager = components.get('diary_manager')
        self.checkin_manager = components.get('checkin_manager')
        self.snapshot_manager = components.get('snapshot_manager')
        
        self.current_emotion = 'neutral'
        self.emotion_confidence = 0
        self.video_thread = None
        self.is_capturing = False
        
        self.chat_history = []
        
        self.setWindowTitle(f'{APP_CONFIG["name"]} - {self.current_user["display_name"]}')
        self.setMinimumSize(GUI_CONFIG['window_width'], GUI_CONFIG['window_height'])
        
        self._init_ui()
        self._init_timers()
        self._check_daily_checkin()

    def _init_ui(self):
        self.setStyleSheet(f'''
            QMainWindow {{
                background-color: {GUI_CONFIG['bg_color']};
            }}
            QWidget {{
                font-family: {GUI_CONFIG['font_family']};
            }}
            QTabWidget::pane {{
                border: none;
                background-color: {GUI_CONFIG['bg_color']};
            }}
            QTabBar::tab {{
                background-color: #FFE0E0;
                color: #FF6B6B;
                padding: 12px 25px;
                border-top-left-radius: 10px;
                border-top-right-radius: 10px;
                font-size: 14px;
                font-weight: bold;
            }}
            QTabBar::tab:selected {{
                background-color: #FF6B6B;
                color: white;
            }}
            QPushButton {{
                padding: 10px 20px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: bold;
                border: none;
            }}
            QPushButton#primaryBtn {{
                background-color: #FF6B6B;
                color: white;
            }}
            QPushButton#primaryBtn:hover {{
                background-color: #FF5252;
            }}
            QPushButton#secondaryBtn {{
                background-color: white;
                color: #FF6B6B;
                border: 2px solid #FF6B6B;
            }}
            QPushButton#secondaryBtn:hover {{
                background-color: #FFF5F5;
            }}
            QTextEdit {{
                border: 2px solid #FFE0E0;
                border-radius: 10px;
                background-color: white;
                padding: 10px;
                font-size: 14px;
            }}
            QTextEdit:focus {{
                border-color: #FF6B6B;
            }}
            QLineEdit {{
                border: 2px solid #FFE0E0;
                border-radius: 8px;
                background-color: white;
                padding: 8px;
                font-size: 14px;
            }}
            QLineEdit:focus {{
                border-color: #FF6B6B;
            }}
            QScrollBar:vertical {{
                background-color: #FFF5F5;
                width: 10px;
                border-radius: 5px;
            }}
            QScrollBar::handle:vertical {{
                background-color: #FF6B6B;
                border-radius: 5px;
                min-height: 20px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        ''')
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(10)
        
        header = self._create_header()
        main_layout.addWidget(header)
        
        self.tab_widget = QTabWidget()
        
        companion_tab = self._create_companion_tab()
        self.tab_widget.addTab(companion_tab, '  陪伴聊天  ')
        
        camera_tab = self._create_camera_tab()
        self.tab_widget.addTab(camera_tab, '  情绪检测  ')
        
        diary_tab = self._create_diary_tab()
        self.tab_widget.addTab(diary_tab, '  心情日记  ')
        
        checkin_tab = self._create_checkin_tab()
        self.tab_widget.addTab(checkin_tab, '  打卡记录  ')
        
        stats_tab = self._create_stats_tab()
        self.tab_widget.addTab(stats_tab, '  统计分析  ')
        
        settings_tab = self._create_settings_tab()
        self.tab_widget.addTab(settings_tab, '  设置  ')
        
        main_layout.addWidget(self.tab_widget)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(f'欢迎回来, {self.current_user["display_name"]}！💕')

    def _create_header(self):
        header = RoundedFrame(bg_color=QColor('#FFFFFF'))
        header.setFixedHeight(60)
        
        layout = QHBoxLayout(header)
        layout.setContentsMargins(15, 10, 15, 10)
        
        emoji_label = QLabel('💕')
        emoji_label.setFont(QFont('Segoe UI Emoji', 24))
        layout.addWidget(emoji_label)
        
        title_label = QLabel(APP_CONFIG['name'])
        title_label.setFont(QFont('Microsoft YaHei', 16, QFont.Bold))
        title_label.setStyleSheet('color: #FF6B6B;')
        layout.addWidget(title_label)
        
        layout.addStretch()
        
        self.current_mood_label = QLabel()
        self._update_mood_display('neutral', 0)
        layout.addWidget(self.current_mood_label)
        
        user_label = QLabel(f'👤 {self.current_user["display_name"]}')
        user_label.setFont(QFont('Microsoft YaHei', 12))
        layout.addWidget(user_label)
        
        return header

    def _update_mood_display(self, emotion, confidence):
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        
        if confidence > 0:
            text = f'{emoji} {cn} {confidence:.0f}%'
        else:
            text = f'{emoji} {cn}'
        
        self.current_mood_label.setText(text)
        self.current_mood_label.setFont(QFont('Microsoft YaHei', 12))
        self.current_mood_label.setStyleSheet(f'''
            QLabel {{
                background-color: {EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')}20;
                color: {EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')};
                padding: 5px 15px;
                border-radius: 15px;
            }}
        ''')

    def _create_companion_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)
        
        emotion_frame = RoundedFrame(bg_color=QColor('#FFFFFF'))
        emotion_layout = QVBoxLayout(emotion_frame)
        emotion_layout.setSpacing(10)
        
        title_label = QLabel('当前情绪状态')
        title_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        title_label.setStyleSheet('color: #FF6B6B;')
        emotion_layout.addWidget(title_label)
        
        self.emotion_circle = EmotionCircleWidget()
        emotion_layout.addWidget(self.emotion_circle, alignment=Qt.AlignCenter)
        
        self.emotion_desc_label = QLabel()
        self.emotion_desc_label.setWordWrap(True)
        self.emotion_desc_label.setAlignment(Qt.AlignCenter)
        self.emotion_desc_label.setFont(QFont('Microsoft YaHei', 11))
        self.emotion_desc_label.setStyleSheet('color: #666666;')
        self.emotion_desc_label.setText(EMOTION_CONFIG['emotion_descriptions'].get('neutral', ''))
        emotion_layout.addWidget(self.emotion_desc_label)
        
        quick_actions = QGridLayout()
        quick_actions.setSpacing(10)
        
        quick_moods = [
            ('😊', '我很开心', 'happy'),
            ('😢', '我有点难过', 'sad'),
            ('😠', '我有点生气', 'angry'),
            ('😐', '我很平静', 'neutral')
        ]
        
        for i, (emoji, text, emotion) in enumerate(quick_moods):
            btn = QPushButton(f'{emoji} {text}')
            btn.setStyleSheet(f'''
                QPushButton {{
                    background-color: {EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')}20;
                    color: {EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')};
                    border: none;
                    border-radius: 15px;
                    padding: 10px;
                    font-size: 13px;
                }}
                QPushButton:hover {{
                    background-color: {EMOTION_CONFIG['emotion_colors'].get(emotion, '#A9A9A9')}40;
                }}
            ''')
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, e=emotion: self._quick_mood_selected(e))
            row = i // 2
            col = i % 2
            quick_actions.addWidget(btn, row, col)
        
        emotion_layout.addLayout(quick_actions)
        
        left_layout.addWidget(emotion_frame)
        
        quote_frame = RoundedFrame(bg_color=QColor('#FFF8F0'))
        quote_layout = QVBoxLayout(quote_frame)
        
        quote_title = QLabel('💝 今日暖心语录')
        quote_title.setFont(QFont('Microsoft YaHei', 12, QFont.Bold))
        quote_title.setStyleSheet('color: #FF6B6B;')
        quote_layout.addWidget(quote_title)
        
        self.quote_label = QLabel()
        self.quote_label.setWordWrap(True)
        self.quote_label.setFont(QFont('Microsoft YaHei', 11))
        self.quote_label.setStyleSheet('color: #666666;')
        self.quote_label.setText('点击开始检测或选择心情，获取专属暖心语录')
        quote_layout.addWidget(self.quote_label)
        
        left_layout.addWidget(quote_frame)
        
        splitter.addWidget(left_panel)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(10)
        
        chat_frame = RoundedFrame(bg_color=QColor('#FFFFFF'))
        chat_layout = QVBoxLayout(chat_frame)
        
        chat_title = QLabel('💬 与小助手聊天')
        chat_title.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        chat_title.setStyleSheet('color: #FF6B6B;')
        chat_layout.addWidget(chat_title)
        
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        self.chat_container = QWidget()
        self.chat_container_layout = QVBoxLayout(self.chat_container)
        self.chat_container_layout.addStretch()
        
        self.chat_scroll.setWidget(self.chat_container)
        chat_layout.addWidget(self.chat_scroll)
        
        input_layout = QHBoxLayout()
        
        self.chat_input = QTextEdit()
        self.chat_input.setMaximumHeight(80)
        self.chat_input.setPlaceholderText('输入想说的话，让我陪伴你...')
        input_layout.addWidget(self.chat_input)
        
        send_btn = QPushButton('发送')
        send_btn.setObjectName('primaryBtn')
        send_btn.setMinimumWidth(80)
        send_btn.clicked.connect(self._send_chat_message)
        input_layout.addWidget(send_btn)
        
        chat_layout.addLayout(input_layout)
        
        right_layout.addWidget(chat_frame)
        
        splitter.addWidget(right_panel)
        
        splitter.setSizes([350, 450])
        
        layout.addWidget(splitter)
        
        return widget

    def _create_camera_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet('''
            QLabel {
                background-color: #2C2C2C;
                border-radius: 15px;
                border: 3px solid #FF6B6B;
            }
        ''')
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFont(QFont('Microsoft YaHei', 16))
        self.video_label.setStyleSheet(self.video_label.styleSheet() + 'color: #FFFFFF;')
        self.video_label.setText('📷 点击"开始检测"开启摄像头\n\n识别你的面部表情，了解当前情绪状态')
        
        layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
        
        control_layout = QHBoxLayout()
        control_layout.addStretch()
        
        self.camera_start_btn = QPushButton('📷 开始检测')
        self.camera_start_btn.setObjectName('primaryBtn')
        self.camera_start_btn.setMinimumWidth(150)
        self.camera_start_btn.setMinimumHeight(50)
        self.camera_start_btn.clicked.connect(self._toggle_camera)
        control_layout.addWidget(self.camera_start_btn)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        tips_frame = RoundedFrame(bg_color=QColor('#FFF5F5'))
        tips_layout = QHBoxLayout(tips_frame)
        
        tips_icon = QLabel('💡')
        tips_icon.setFont(QFont('Segoe UI Emoji', 20))
        tips_layout.addWidget(tips_icon)
        
        tips_text = QLabel('提示：在光线充足的环境下，正对摄像头，表情识别效果更好哦！')
        tips_text.setWordWrap(True)
        tips_text.setStyleSheet('color: #666666;')
        tips_layout.addWidget(tips_text)
        
        layout.addWidget(tips_frame)
        
        return widget

    def _create_diary_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        self.mood_selector = MoodSelectorWidget()
        self.mood_selector.mood_selected.connect(self._on_diary_mood_selected)
        layout.addWidget(self.mood_selector)
        
        self.diary_mood_label = QLabel('请选择今天的心情')
        self.diary_mood_label.setAlignment(Qt.AlignCenter)
        self.diary_mood_label.setFont(QFont('Microsoft YaHei', 12))
        layout.addWidget(self.diary_mood_label)
        
        self.diary_input = QTextEdit()
        self.diary_input.setMinimumHeight(200)
        self.diary_input.setPlaceholderText('写下今天的心情和感受...\n\n可以是开心的事、烦恼的事，或者只是随便写点什么。')
        layout.addWidget(self.diary_input)
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        save_diary_btn = QPushButton('💾 保存日记')
        save_diary_btn.setObjectName('primaryBtn')
        save_diary_btn.setMinimumWidth(120)
        save_diary_btn.setMinimumHeight(40)
        save_diary_btn.clicked.connect(self._save_diary)
        btn_layout.addWidget(save_diary_btn)
        
        btn_layout.addSpacing(20)
        
        analyze_btn = QPushButton('🤖 AI分析')
        analyze_btn.setObjectName('secondaryBtn')
        analyze_btn.setMinimumWidth(120)
        analyze_btn.setMinimumHeight(40)
        analyze_btn.clicked.connect(self._analyze_diary)
        btn_layout.addWidget(analyze_btn)
        
        btn_layout.addStretch()
        layout.addLayout(btn_layout)
        
        self.ai_analysis_label = QLabel()
        self.ai_analysis_label.setWordWrap(True)
        self.ai_analysis_label.setStyleSheet('''
            QLabel {
                background-color: #FFF8F0;
                padding: 15px;
                border-radius: 10px;
                color: #333333;
            }
        ''')
        self.ai_analysis_label.hide()
        layout.addWidget(self.ai_analysis_label)
        
        history_label = QLabel('📖 最近日记')
        history_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        history_label.setStyleSheet('color: #FF6B6B;')
        layout.addWidget(history_label)
        
        self.diary_list = QListWidget()
        self.diary_list.setStyleSheet('''
            QListWidget {
                background-color: white;
                border: 2px solid #FFE0E0;
                border-radius: 10px;
            }
            QListWidget::item {
                padding: 10px;
                border-bottom: 1px solid #FFE0E0;
            }
            QListWidget::item:selected {
                background-color: #FFF5F5;
            }
        ''')
        self.diary_list.itemClicked.connect(self._load_diary_item)
        layout.addWidget(self.diary_list)
        
        self._load_recent_diaries()
        
        return widget

    def _create_checkin_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        today_checkin = RoundedFrame(bg_color=QColor('#FFFFFF'))
        today_layout = QVBoxLayout(today_checkin)
        
        title = QLabel(f'📅 {date.today().strftime("%Y年%m月%d日")} 打卡')
        title.setFont(QFont('Microsoft YaHei', 16, QFont.Bold))
        title.setStyleSheet('color: #FF6B6B;')
        today_layout.addWidget(title)
        
        today_checkin_mood = MoodSelectorWidget()
        today_checkin_mood.mood_selected.connect(self._on_checkin_mood_selected)
        today_layout.addWidget(today_checkin_mood)
        
        self.checkin_note = QLineEdit()
        self.checkin_note.setPlaceholderText('添加一句打卡心语（可选）')
        today_layout.addWidget(self.checkin_note)
        
        self.checkin_btn = QPushButton('✨ 完成今日打卡')
        self.checkin_btn.setObjectName('primaryBtn')
        self.checkin_btn.setMinimumHeight(50)
        self.checkin_btn.clicked.connect(self._do_checkin)
        today_layout.addWidget(self.checkin_btn)
        
        layout.addWidget(today_checkin)
        
        streak_frame = RoundedFrame(bg_color=QColor('#FFF8F0'))
        streak_layout = QHBoxLayout(streak_frame)
        
        streak_info = self.checkin_manager.get_streak_info(self.current_user['id'])
        
        current_streak = QVBoxLayout()
        current_streak_label = QLabel(f'🔥 连续打卡')
        current_streak_label.setStyleSheet('color: #FF6B6B; font-weight: bold;')
        current_streak.addWidget(current_streak_label)
        
        current_streak_num = QLabel(str(streak_info['current_streak']))
        current_streak_num.setFont(QFont('Microsoft YaHei', 36, QFont.Bold))
        current_streak_num.setStyleSheet('color: #FF6B6B;')
        current_streak.addWidget(current_streak_num)
        
        current_streak_unit = QLabel('天')
        current_streak_unit.setStyleSheet('color: #FF6B6B;')
        current_streak.addWidget(current_streak_unit)
        
        streak_layout.addLayout(current_streak)
        
        streak_layout.addSpacing(30)
        
        max_streak = QVBoxLayout()
        max_streak_label = QLabel(f'🏆 最高记录')
        max_streak_label.setStyleSheet('color: #FFD700; font-weight: bold;')
        max_streak.addWidget(max_streak_label)
        
        max_streak_num = QLabel(str(streak_info['max_streak']))
        max_streak_num.setFont(QFont('Microsoft YaHei', 36, QFont.Bold))
        max_streak_num.setStyleSheet('color: #FFD700;')
        max_streak.addWidget(max_streak_num)
        
        max_streak_unit = QLabel('天')
        max_streak_unit.setStyleSheet('color: #FFD700;')
        max_streak.addWidget(max_streak_unit)
        
        streak_layout.addLayout(max_streak)
        
        streak_layout.addSpacing(30)
        
        total_checkin = QVBoxLayout()
        total_label = QLabel(f'📊 总打卡数')
        total_label.setStyleSheet('color: #666666; font-weight: bold;')
        total_checkin.addWidget(total_label)
        
        total_num = QLabel(str(streak_info['total_checkins']))
        total_num.setFont(QFont('Microsoft YaHei', 36, QFont.Bold))
        total_num.setStyleSheet('color: #666666;')
        total_checkin.addWidget(total_num)
        
        total_unit = QLabel('次')
        total_unit.setStyleSheet('color: #666666;')
        total_checkin.addWidget(total_unit)
        
        streak_layout.addLayout(total_checkin)
        
        streak_layout.addStretch()
        layout.addWidget(streak_frame)
        
        history_label = QLabel('📋 打卡历史')
        history_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        history_label.setStyleSheet('color: #FF6B6B;')
        layout.addWidget(history_label)
        
        self.checkin_list = QListWidget()
        self.checkin_list.setStyleSheet('''
            QListWidget {
                background-color: white;
                border: 2px solid #FFE0E0;
                border-radius: 10px;
            }
            QListWidget::item {
                padding: 10px;
                border-bottom: 1px solid #FFE0E0;
            }
        ''')
        layout.addWidget(self.checkin_list)
        
        self._load_checkin_history()
        
        return widget

    def _create_stats_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel('统计周期:'))
        
        self.stats_period = QComboBox()
        self.stats_period.addItems(['最近7天', '最近30天', '最近90天'])
        control_layout.addWidget(self.stats_period)
        
        refresh_btn = QPushButton('🔄 刷新统计')
        refresh_btn.setObjectName('secondaryBtn')
        refresh_btn.clicked.connect(self._refresh_stats)
        control_layout.addWidget(refresh_btn)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        self.stats_content = QLabel()
        self.stats_content.setAlignment(Qt.AlignCenter)
        self.stats_content.setStyleSheet('''
            QLabel {
                background-color: white;
                border-radius: 15px;
                padding: 20px;
                font-size: 16px;
                color: #666666;
            }
        ''')
        self.stats_content.setText('点击"刷新统计"查看情绪统计')
        layout.addWidget(self.stats_content)
        
        return widget

    def _create_settings_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(20)
        
        api_frame = RoundedFrame(bg_color=QColor('#FFFFFF'))
        api_layout = QFormLayout(api_frame)
        
        api_title = QLabel('🤖 大模型API设置')
        api_title.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        api_title.setStyleSheet('color: #FF6B6B;')
        api_layout.addRow(api_title)
        
        api_layout.addRow('选择服务商:', QLabel())
        
        self.api_provider = QComboBox()
        providers = list(LLM_API_CONFIG['providers'].keys())
        self.api_provider.addItems(providers)
        api_layout.addRow('API服务商:', self.api_provider)
        
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText('请输入API Key')
        api_layout.addRow('API Key:', self.api_key_input)
        
        test_api_btn = QPushButton('测试连接')
        test_api_btn.setObjectName('secondaryBtn')
        test_api_btn.clicked.connect(self._test_api_connection)
        api_layout.addRow(test_api_btn)
        
        layout.addWidget(api_frame)
        
        about_frame = RoundedFrame(bg_color=QColor('#FFFFFF'))
        about_layout = QVBoxLayout(about_frame)
        
        about_title = QLabel('ℹ️ 关于')
        about_title.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        about_title.setStyleSheet('color: #FF6B6B;')
        about_layout.addWidget(about_title)
        
        about_text = QLabel(f'''
            <p><b>{APP_CONFIG['name']}</b></p>
            <p>版本: {APP_CONFIG['version']}</p>
            <p>{APP_CONFIG['description']}</p>
            <p style="color: #999999; font-size: 11px;">
                一个温暖贴心的桌面情绪陪伴助手<br>
                帮助你了解自己的情绪，陪伴你度过每一天
            </p>
        ''')
        about_text.setStyleSheet('color: #333333;')
        about_layout.addWidget(about_text)
        
        layout.addWidget(about_frame)
        
        layout.addStretch()
        
        return widget

    def _init_timers(self):
        self.chat_scroll_timer = QTimer()
        self.chat_scroll_timer.timeout.connect(self._scroll_chat_to_bottom)

    def _check_daily_checkin(self):
        if self.current_user.get('is_guest'):
            return
        
        today_checkin = self.checkin_manager.get_today_checkin(self.current_user['id'])
        if today_checkin:
            self.checkin_btn.setEnabled(False)
            self.checkin_btn.setText('✅ 今日已打卡')

    def _toggle_camera(self):
        if self.is_capturing:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if self.camera_capture.start():
            self.is_capturing = True
            self.camera_start_btn.setText('⏹️ 停止检测')
            self.camera_start_btn.setStyleSheet('''
                QPushButton {
                    background-color: #666666;
                    color: white;
                    padding: 10px 20px;
                    border-radius: 8px;
                    font-size: 14px;
                    font-weight: bold;
                    border: none;
                }
                QPushButton:hover {
                    background-color: #555555;
                }
            ''')
            
            self.video_thread = VideoThread(self.camera_capture, self.emotion_detector)
            self.video_thread.frame_ready.connect(self._on_frame_ready)
            self.video_thread.emotion_detected.connect(self._on_camera_emotion)
            self.video_thread.start()
            
            self.status_bar.showMessage('📷 摄像头已启动，正在检测情绪...')
        else:
            QMessageBox.warning(self, '错误', '无法启动摄像头，请检查设备连接')

    def _stop_camera(self):
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread = None
        
        self.camera_capture.stop()
        self.is_capturing = False
        self.camera_start_btn.setText('📷 开始检测')
        self.camera_start_btn.setObjectName('primaryBtn')
        
        self.video_label.clear()
        self.video_label.setText('📷 点击"开始检测"开启摄像头\n\n识别你的面部表情，了解当前情绪状态')
        
        self.status_bar.showMessage('摄像头已停止')

    def _on_frame_ready(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)

    def _on_camera_emotion(self, emotion_data):
        emotion = emotion_data['emotion']
        confidence = emotion_data['confidence']
        
        self.current_emotion = emotion
        self.emotion_confidence = confidence
        
        self._update_mood_display(emotion, confidence)
        self.emotion_circle.set_emotion(emotion, confidence)
        
        description = EMOTION_CONFIG['emotion_descriptions'].get(emotion, '')
        self.emotion_desc_label.setText(description)
        
        if self.multimodal:
            self.multimodal.record_face_emotion(emotion_data)
        
        if self.mood_companion:
            interventions = self.mood_companion.update_emotion(emotion_data)
            if interventions:
                for intervention in interventions:
                    if intervention['priority'] == 'high':
                        self._add_chat_message(intervention['message'], is_user=False)
        
        if self.snapshot_manager and not self.current_user.get('is_guest'):
            self.snapshot_manager.save_snapshot(
                user_id=self.current_user['id'],
                emotion_data=emotion_data,
                source='camera'
            )

    def _quick_mood_selected(self, emotion):
        self.current_emotion = emotion
        self.emotion_confidence = 80.0
        
        self._update_mood_display(emotion, 80.0)
        self.emotion_circle.set_emotion(emotion, 80.0)
        
        description = EMOTION_CONFIG['emotion_descriptions'].get(emotion, '')
        self.emotion_desc_label.setText(description)
        
        from config import QUOTES_CONFIG
        quotes = QUOTES_CONFIG['by_emotion'].get(emotion, QUOTES_CONFIG['general'])
        if quotes:
            import random
            quote = random.choice(quotes)
            self.quote_label.setText(quote)
        
        emotion_data = {
            'emotion': emotion,
            'confidence': 80.0,
            'predictions': {e: 0.0 for e in EMOTION_CONFIG['emotions']}
        }
        emotion_data['predictions'][emotion] = 80.0
        
        if self.multimodal:
            self.multimodal.record_face_emotion(emotion_data)
        
        if self.snapshot_manager and not self.current_user.get('is_guest'):
            self.snapshot_manager.save_snapshot(
                user_id=self.current_user['id'],
                emotion_data=emotion_data,
                source='manual'
            )
        
        self.status_bar.showMessage(f'已选择心情: {EMOTION_CONFIG["emotion_cn"].get(emotion, emotion)}')

    def _send_chat_message(self):
        text = self.chat_input.toPlainText().strip()
        if not text:
            return
        
        self._add_chat_message(text, is_user=True)
        self.chat_input.clear()
        
        if self.multimodal:
            self.multimodal.record_text(text)
        
        emotion_context = None
        if self.mood_companion:
            import inspect
            method = getattr(self.mood_companion, '_get_emotion_context', None)
            if method and callable(method):
                emotion_context = method()
        
        if self.llm_client and self.llm_client.is_available():
            response = self.llm_client.chat(text, emotion_context)
            reply = response['response']
            if response.get('is_fallback'):
                reply = '(离线模式) ' + reply
        else:
            from config import QUOTES_CONFIG
            quotes = QUOTES_CONFIG['by_emotion'].get(self.current_emotion, QUOTES_CONFIG['general'])
            import random
            reply = random.choice(quotes)
        
        self._add_chat_message(reply, is_user=False)

    def _add_chat_message(self, text, is_user=False):
        bubble = ChatBubble(text, is_user)
        self.chat_container_layout.insertWidget(self.chat_container_layout.count() - 1, bubble)
        
        self.chat_scroll_timer.start(100)

    def _scroll_chat_to_bottom(self):
        self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum()
        )
        self.chat_scroll_timer.stop()

    def _on_diary_mood_selected(self, emotion):
        self.selected_diary_mood = emotion
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        self.diary_mood_label.setText(f'已选择: {emoji} {cn}')

    def _save_diary(self):
        if self.current_user.get('is_guest'):
            QMessageBox.information(self, '提示', '游客模式无法保存日记，请先登录注册')
            return
        
        content = self.diary_input.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, '提示', '请写下你的心情')
            return
        
        if not hasattr(self, 'selected_diary_mood'):
            QMessageBox.warning(self, '提示', '请选择今天的心情')
            return
        
        diary_id, error = self.diary_manager.save_diary(
            user_id=self.current_user['id'],
            content=content,
            mood=self.selected_diary_mood
        )
        
        if error:
            QMessageBox.warning(self, '错误', error)
        else:
            QMessageBox.information(self, '成功', '日记已保存！')
            self._load_recent_diaries()

    def _analyze_diary(self):
        content = self.diary_input.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, '提示', '请先写下你的心情')
            return
        
        mood = getattr(self, 'selected_diary_mood', 'neutral')
        
        if self.llm_client and self.llm_client.is_available():
            result = self.llm_client.analyze_diary(content, mood)
            analysis = result['analysis']
        else:
            from config import QUOTES_CONFIG
            import random
            quotes = QUOTES_CONFIG['by_emotion'].get(mood, QUOTES_CONFIG['general'])
            analysis = f'(离线模式)\n\n感谢你写下今天的心情。\n\n{random.choice(quotes)}'
        
        self.ai_analysis_label.setText(f'🤖 AI分析：\n\n{analysis}')
        self.ai_analysis_label.show()

    def _load_recent_diaries(self):
        if self.current_user.get('is_guest'):
            return
        
        diaries = self.diary_manager.get_diaries(self.current_user['id'], limit=10)
        
        self.diary_list.clear()
        
        for diary in diaries:
            emoji = EMOTION_CONFIG['emotion_emojis'].get(diary['mood'], '😐')
            cn = EMOTION_CONFIG['emotion_cn'].get(diary['mood'], diary['mood'])
            preview = diary['content'][:50] + '...' if len(diary['content']) > 50 else diary['content']
            
            item_text = f'{emoji} {diary["date"]} - {cn}\n{preview}'
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, diary)
            self.diary_list.addItem(item)

    def _load_diary_item(self, item):
        diary = item.data(Qt.UserRole)
        if diary:
            self.diary_input.setPlainText(diary['content'])
            self.selected_diary_mood = diary['mood']
            cn = EMOTION_CONFIG['emotion_cn'].get(diary['mood'], diary['mood'])
            emoji = EMOTION_CONFIG['emotion_emojis'].get(diary['mood'], '😐')
            self.diary_mood_label.setText(f'已选择: {emoji} {cn}')
            
            if diary.get('ai_analysis'):
                self.ai_analysis_label.setText(f'🤖 AI分析：\n\n{diary["ai_analysis"]}')
                self.ai_analysis_label.show()

    def _on_checkin_mood_selected(self, emotion):
        self.selected_checkin_mood = emotion

    def _do_checkin(self):
        if self.current_user.get('is_guest'):
            QMessageBox.information(self, '提示', '游客模式无法打卡，请先登录注册')
            return
        
        if not hasattr(self, 'selected_checkin_mood'):
            QMessageBox.warning(self, '提示', '请选择今天的心情')
            return
        
        note = self.checkin_note.text().strip()
        
        checkin_id = self.checkin_manager.checkin(
            user_id=self.current_user['id'],
            mood=self.selected_checkin_mood,
            note=note if note else None
        )
        
        if checkin_id:
            QMessageBox.information(self, '成功', '✨ 打卡成功！\n\n坚持打卡，了解自己的情绪变化！')
            self.checkin_btn.setEnabled(False)
            self.checkin_btn.setText('✅ 今日已打卡')
            self._load_checkin_history()
            
            streak_info = self.checkin_manager.get_streak_info(self.current_user['id'])
            self.status_bar.showMessage(
                f'🔥 连续打卡 {streak_info["current_streak"]} 天！'
            )

    def _load_checkin_history(self):
        if self.current_user.get('is_guest'):
            return
        
        checkins = self.checkin_manager.get_checkin_history(self.current_user['id'], days=30)
        
        self.checkin_list.clear()
        
        for checkin in checkins:
            emoji = EMOTION_CONFIG['emotion_emojis'].get(checkin['mood'], '😐')
            cn = EMOTION_CONFIG['emotion_cn'].get(checkin['mood'], checkin['mood'])
            note = f' - {checkin["note"]}' if checkin.get('note') else ''
            
            item_text = f'{emoji} {checkin["date"]} - {cn}{note}'
            self.checkin_list.addItem(QListWidgetItem(item_text))

    def _refresh_stats(self):
        period = self.stats_period.currentText()
        days_map = {
            '最近7天': 7,
            '最近30天': 30,
            '最近90天': 90
        }
        days = days_map.get(period, 7)
        
        if self.current_user.get('is_guest'):
            self.stats_content.setText('游客模式无统计数据，请先登录注册')
            return
        
        checkin_stats = self.checkin_manager.get_checkin_statistics(
            self.current_user['id'], days=days
        )
        
        snapshot_stats = self.snapshot_manager.get_snapshot_statistics(
            self.current_user['id'], hours=days * 24
        )
        
        stats_text = f'📊 统计周期: 最近{days}天\n\n'
        
        if checkin_stats['total_checkins'] > 0:
            stats_text += f'✅ 打卡次数: {checkin_stats["total_checkins"]}次\n'
            stats_text += '   情绪分布:\n'
            
            for emotion, data in checkin_stats['mood_distribution'].items():
                emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
                cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
                stats_text += f'   {emoji} {cn}: {data["count"]}次 ({data["percentage"]:.1f}%)\n'
        
        if snapshot_stats['total_snapshots'] > 0:
            stats_text += f'\n📷 情绪快照: {snapshot_stats["total_snapshots"]}次\n'
            stats_text += '   实时情绪分布:\n'
            
            for emotion, data in snapshot_stats['emotion_distribution'].items():
                emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
                cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
                stats_text += f'   {emoji} {cn}: {data["count"]}次 ({data["percentage"]:.1f}%)\n'
        
        if checkin_stats['total_checkins'] == 0 and snapshot_stats['total_snapshots'] == 0:
            stats_text += '暂无统计数据\n\n多打卡、多使用情绪检测，就能看到统计啦！'
        
        self.stats_content.setText(stats_text)

    def _test_api_connection(self):
        provider = self.api_provider.currentText()
        api_key = self.api_key_input.text().strip()
        
        if not api_key:
            QMessageBox.warning(self, '提示', '请输入API Key')
            return
        
        if self.llm_client:
            self.llm_client.set_provider(provider)
            self.llm_client.api_key = api_key
            
            if self.llm_client.is_available():
                response = self.llm_client.chat('你好，请简单回复')
                if response['success']:
                    QMessageBox.information(self, '成功', f'API连接成功！\n\n测试回复: {response["response"][:50]}...')
                else:
                    QMessageBox.warning(self, '失败', f'API连接失败: {response.get("error", "未知错误")}')
            else:
                QMessageBox.warning(self, '提示', 'requests库未安装，无法测试API连接')

    def closeEvent(self, event):
        if self.video_thread:
            self.video_thread.stop()
        if self.camera_capture:
            self.camera_capture.stop()
        
        event.accept()


def run_application():
    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor('#FFF5F5'))
    palette.setColor(QPalette.WindowText, QColor('#333333'))
    palette.setColor(QPalette.Base, Qt.white)
    palette.setColor(QPalette.AlternateBase, QColor('#FFF5F5'))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, QColor('#333333'))
    palette.setColor(QPalette.Text, QColor('#333333'))
    palette.setColor(QPalette.Button, QColor('#FFFFFF'))
    palette.setColor(QPalette.ButtonText, QColor('#FF6B6B'))
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor('#FF6B6B'))
    palette.setColor(QPalette.HighlightedText, Qt.white)
    app.setPalette(palette)
    
    return app
