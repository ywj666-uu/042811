import sys
import cv2
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QTabWidget,
    QGroupBox, QFormLayout, QMessageBox, QSplitter, QFrame, QScrollArea,
    QGridLayout, QDialog, QDialogButtonBox, QSpinBox, QDateEdit,
    QCheckBox, QProgressBar, QStatusBar
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QDate
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor

from config import GUI_CONFIG, EMOTION_CONFIG


class LoginDialog(QDialog):
    def __init__(self, user_manager, parent=None):
        super().__init__(parent)
        self.user_manager = user_manager
        self.current_user = None
        self.setWindowTitle('登录 - 实时微表情情绪反馈系统')
        self.setMinimumWidth(400)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        title_label = QLabel('实时微表情情绪反馈系统')
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFont(QFont('Microsoft YaHei', 16, QFont.Bold))
        layout.addWidget(title_label)
        
        layout.addSpacing(20)
        
        self.tab_widget = QTabWidget()
        
        login_widget = QWidget()
        login_layout = QFormLayout(login_widget)
        
        self.login_username = QLineEdit()
        self.login_username.setPlaceholderText('请输入用户名')
        login_layout.addRow('用户名:', self.login_username)
        
        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.Password)
        self.login_password.setPlaceholderText('请输入密码')
        login_layout.addRow('密码:', self.login_password)
        
        login_btn = QPushButton('登录')
        login_btn.clicked.connect(self._handle_login)
        login_layout.addRow(login_btn)
        
        self.tab_widget.addTab(login_widget, '登录')
        
        register_widget = QWidget()
        register_layout = QFormLayout(register_widget)
        
        self.reg_username = QLineEdit()
        self.reg_username.setPlaceholderText('请输入用户名')
        register_layout.addRow('用户名:', self.reg_username)
        
        self.reg_display_name = QLineEdit()
        self.reg_display_name.setPlaceholderText('请输入显示名称')
        register_layout.addRow('显示名称:', self.reg_display_name)
        
        self.reg_email = QLineEdit()
        self.reg_email.setPlaceholderText('请输入邮箱（可选）')
        register_layout.addRow('邮箱:', self.reg_email)
        
        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.Password)
        self.reg_password.setPlaceholderText('请输入密码')
        register_layout.addRow('密码:', self.reg_password)
        
        self.reg_confirm_password = QLineEdit()
        self.reg_confirm_password.setEchoMode(QLineEdit.Password)
        self.reg_confirm_password.setPlaceholderText('请确认密码')
        register_layout.addRow('确认密码:', self.reg_confirm_password)
        
        register_btn = QPushButton('注册')
        register_btn.clicked.connect(self._handle_register)
        register_layout.addRow(register_btn)
        
        self.tab_widget.addTab(register_widget, '注册')
        
        layout.addWidget(self.tab_widget)
        
        button_box = QDialogButtonBox(QDialogButtonBox.Cancel)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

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
        email = self.reg_email.text().strip()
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
            display_name=display_name or username,
            email=email if email else None
        )
        
        if user:
            QMessageBox.information(self, '成功', '注册成功！请登录')
            self.tab_widget.setCurrentIndex(0)
            self.login_username.setText(username)
        else:
            QMessageBox.warning(self, '错误', '用户名已存在')


class VideoThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    emotions_detected = pyqtSignal(list)
    
    def __init__(self, camera_capture, emotion_processor):
        super().__init__()
        self.camera_capture = camera_capture
        self.emotion_processor = emotion_processor
        self.is_running = False
        
    def run(self):
        self.is_running = True
        while self.is_running:
            frame = self.camera_capture.get_frame()
            if frame is not None:
                processed_frame, emotions = self.emotion_processor.process_frame(frame)
                self.frame_ready.emit(processed_frame)
                if emotions:
                    self.emotions_detected.emit(emotions)
            self.msleep(30)
    
    def stop(self):
        self.is_running = False
        self.wait()


class MainWindow(QMainWindow):
    def __init__(self, user, user_manager, emotion_data_manager, 
                 camera_capture, emotion_processor, visualizer, 
                 recommendation_engine, parent=None):
        super().__init__(parent)
        
        self.current_user = user
        self.user_manager = user_manager
        self.emotion_data_manager = emotion_data_manager
        self.camera_capture = camera_capture
        self.emotion_processor = emotion_processor
        self.visualizer = visualizer
        self.recommendation_engine = recommendation_engine
        
        self.current_session = None
        self.emotion_history = []
        self.video_thread = None
        self.is_capturing = False
        
        self.setWindowTitle(GUI_CONFIG['window_title'])
        self.setMinimumSize(GUI_CONFIG['window_width'], GUI_CONFIG['window_height'])
        
        self._init_ui()
        self._init_timers()
        
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        header_widget = self._create_header()
        main_layout.addWidget(header_widget)
        
        self.tab_widget = QTabWidget()
        
        realtime_tab = self._create_realtime_tab()
        self.tab_widget.addTab(realtime_tab, '实时检测')
        
        stats_tab = self._create_statistics_tab()
        self.tab_widget.addTab(stats_tab, '统计分析')
        
        history_tab = self._create_history_tab()
        self.tab_widget.addTab(history_tab, '历史记录')
        
        recommendation_tab = self._create_recommendation_tab()
        self.tab_widget.addTab(recommendation_tab, '个性推荐')
        
        settings_tab = self._create_settings_tab()
        self.tab_widget.addTab(settings_tab, '设置')
        
        main_layout.addWidget(self.tab_widget)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(f'欢迎, {self.current_user["display_name"]}')

    def _create_header(self):
        header = QWidget()
        layout = QHBoxLayout(header)
        
        title_label = QLabel('实时微表情情绪反馈系统')
        title_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        layout.addWidget(title_label)
        
        layout.addStretch()
        
        user_label = QLabel(f'用户: {self.current_user["display_name"]}')
        layout.addWidget(user_label)
        
        logout_btn = QPushButton('退出登录')
        logout_btn.clicked.connect(self._handle_logout)
        layout.addWidget(logout_btn)
        
        return header

    def _create_realtime_tab(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet('background-color: black; border: 2px solid #333;')
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText('摄像头未开启\n点击"开始检测"开始')
        left_layout.addWidget(self.video_label)
        
        control_panel = QWidget()
        control_layout = QHBoxLayout(control_panel)
        
        self.start_btn = QPushButton('开始检测')
        self.start_btn.clicked.connect(self._toggle_capture)
        self.start_btn.setMinimumHeight(40)
        control_layout.addWidget(self.start_btn)
        
        self.session_btn = QPushButton('开始会话记录')
        self.session_btn.clicked.connect(self._toggle_session)
        self.session_btn.setMinimumHeight(40)
        control_layout.addWidget(self.session_btn)
        
        left_layout.addWidget(control_panel)
        
        layout.addWidget(left_panel, 2)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        emotion_group = QGroupBox('当前情绪状态')
        emotion_layout = QVBoxLayout(emotion_group)
        
        self.current_emotion_label = QLabel('--')
        self.current_emotion_label.setFont(QFont('Microsoft YaHei', 20, QFont.Bold))
        self.current_emotion_label.setAlignment(Qt.AlignCenter)
        emotion_layout.addWidget(self.current_emotion_label)
        
        self.confidence_label = QLabel('置信度: --')
        self.confidence_label.setAlignment(Qt.AlignCenter)
        emotion_layout.addWidget(self.confidence_label)
        
        right_layout.addWidget(emotion_group)
        
        emotion_detail_group = QGroupBox('情绪分布')
        detail_layout = QVBoxLayout(emotion_detail_group)
        
        self.emotion_bars = {}
        emotions = EMOTION_CONFIG['emotions']
        emotion_cn = EMOTION_CONFIG['emotion_cn']
        colors = GUI_CONFIG['chart_colors']
        
        for emotion in emotions:
            bar_widget = QWidget()
            bar_layout = QHBoxLayout(bar_widget)
            bar_layout.setContentsMargins(0, 2, 0, 2)
            
            label = QLabel(emotion_cn.get(emotion, emotion))
            label.setMinimumWidth(60)
            bar_layout.addWidget(label)
            
            progress = QProgressBar()
            progress.setRange(0, 100)
            progress.setValue(0)
            color = colors.get(emotion, '#808080')
            progress.setStyleSheet(f'QProgressBar::chunk {{ background-color: {color}; }}')
            bar_layout.addWidget(progress)
            
            value_label = QLabel('0%')
            value_label.setMinimumWidth(40)
            bar_layout.addWidget(value_label)
            
            self.emotion_bars[emotion] = {
                'progress': progress,
                'label': value_label
            }
            
            detail_layout.addWidget(bar_widget)
        
        right_layout.addWidget(emotion_detail_group)
        
        quote_group = QGroupBox('今日语录')
        quote_layout = QVBoxLayout(quote_group)
        
        self.quote_label = QLabel()
        self.quote_label.setWordWrap(True)
        self.quote_label.setAlignment(Qt.AlignCenter)
        self.quote_label.setFont(QFont('Microsoft YaHei', 10))
        self.quote_label.setText('点击开始检测获取个性化语录')
        quote_layout.addWidget(self.quote_label)
        
        right_layout.addWidget(quote_group)
        
        right_layout.addStretch()
        
        layout.addWidget(right_panel, 1)
        
        return widget

    def _create_statistics_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        control_widget = QWidget()
        control_layout = QHBoxLayout(control_widget)
        
        control_layout.addWidget(QLabel('时间范围:'))
        
        self.stats_range_combo = QComboBox()
        self.stats_range_combo.addItems(['今天', '最近7天', '最近30天', '全部'])
        control_layout.addWidget(self.stats_range_combo)
        
        refresh_btn = QPushButton('刷新')
        refresh_btn.clicked.connect(self._refresh_statistics)
        control_layout.addWidget(refresh_btn)
        
        control_layout.addStretch()
        
        layout.addWidget(control_widget)
        
        content_widget = QWidget()
        content_layout = QGridLayout(content_widget)
        
        self.stats_summary_label = QLabel('统计摘要将显示在这里')
        self.stats_summary_label.setStyleSheet('background-color: #f0f0f0; padding: 10px; border-radius: 5px;')
        content_layout.addWidget(self.stats_summary_label, 0, 0, 1, 2)
        
        self.pie_chart_label = QLabel('饼图')
        self.pie_chart_label.setMinimumSize(300, 300)
        self.pie_chart_label.setStyleSheet('background-color: white; border: 1px solid #ddd;')
        self.pie_chart_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(self.pie_chart_label, 1, 0)
        
        self.bar_chart_label = QLabel('柱状图')
        self.bar_chart_label.setMinimumSize(300, 300)
        self.bar_chart_label.setStyleSheet('background-color: white; border: 1px solid #ddd;')
        self.bar_chart_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(self.bar_chart_label, 1, 1)
        
        self.trend_chart_label = QLabel('趋势图')
        self.trend_chart_label.setMinimumSize(600, 300)
        self.trend_chart_label.setStyleSheet('background-color: white; border: 1px solid #ddd;')
        self.trend_chart_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(self.trend_chart_label, 2, 0, 1, 2)
        
        layout.addWidget(content_widget)
        
        return widget

    def _create_history_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        control_widget = QWidget()
        control_layout = QHBoxLayout(control_widget)
        
        control_layout.addWidget(QLabel('会话列表:'))
        control_layout.addStretch()
        
        load_history_btn = QPushButton('加载历史记录')
        load_history_btn.clicked.connect(self._load_history)
        control_layout.addWidget(load_history_btn)
        
        layout.addWidget(control_widget)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        
        self.history_content = QWidget()
        self.history_layout = QVBoxLayout(self.history_content)
        self.history_layout.addWidget(QLabel('点击"加载历史记录"查看会话历史'))
        self.history_layout.addStretch()
        
        scroll.setWidget(self.history_content)
        layout.addWidget(scroll)
        
        return widget

    def _create_recommendation_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        input_group = QGroupBox('情感分析输入')
        input_layout = QVBoxLayout(input_group)
        
        input_layout.addWidget(QLabel('输入文本进行情感分析（可选）:'))
        
        self.text_input = QTextEdit()
        self.text_input.setMaximumHeight(80)
        self.text_input.setPlaceholderText('在这里输入一段文字，系统将分析情感并给出推荐...')
        input_layout.addWidget(self.text_input)
        
        analyze_btn = QPushButton('分析并获取推荐')
        analyze_btn.clicked.connect(self._analyze_and_recommend)
        input_layout.addWidget(analyze_btn)
        
        layout.addWidget(input_group)
        
        result_group = QGroupBox('推荐结果')
        result_layout = QVBoxLayout(result_group)
        
        self.quote_result_label = QLabel('语录推荐将显示在这里')
        self.quote_result_label.setWordWrap(True)
        self.quote_result_label.setStyleSheet('background-color: #e8f4f8; padding: 15px; border-radius: 5px; font-size: 14px;')
        result_layout.addWidget(self.quote_result_label)
        
        music_group = QGroupBox('音乐推荐')
        music_layout = QVBoxLayout(music_group)
        
        self.music_list = QLabel('音乐推荐将显示在这里')
        self.music_list.setStyleSheet('background-color: white; padding: 10px;')
        music_layout.addWidget(self.music_list)
        
        result_layout.addWidget(music_group)
        
        tips_group = QGroupBox('个性化建议')
        tips_layout = QVBoxLayout(tips_group)
        
        self.tips_label = QLabel('建议将显示在这里')
        self.tips_label.setWordWrap(True)
        tips_layout.addWidget(self.tips_label)
        
        result_layout.addWidget(tips_group)
        
        result_layout.addStretch()
        
        layout.addWidget(result_group)
        
        return widget

    def _create_settings_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        user_group = QGroupBox('用户设置')
        user_form = QFormLayout(user_group)
        
        self.settings_display_name = QLineEdit(self.current_user.get('display_name', ''))
        user_form.addRow('显示名称:', self.settings_display_name)
        
        self.settings_email = QLineEdit(self.current_user.get('email', ''))
        user_form.addRow('邮箱:', self.settings_email)
        
        save_user_btn = QPushButton('保存用户设置')
        save_user_btn.clicked.connect(self._save_user_settings)
        user_form.addRow(save_user_btn)
        
        layout.addWidget(user_group)
        
        camera_group = QGroupBox('摄像头设置')
        camera_form = QFormLayout(camera_group)
        
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(0)
        camera_form.addRow('摄像头索引:', self.camera_index_spin)
        
        self.enhance_low_light_check = QCheckBox('启用低光照增强')
        self.enhance_low_light_check.setChecked(True)
        camera_form.addRow(self.enhance_low_light_check)
        
        self.handle_profile_check = QCheckBox('启用侧脸检测')
        self.handle_profile_check.setChecked(True)
        camera_form.addRow(self.handle_profile_check)
        
        layout.addWidget(camera_group)
        
        api_group = QGroupBox('API设置')
        api_form = QFormLayout(api_group)
        
        self.hf_api_key = QLineEdit()
        self.hf_api_key.setEchoMode(QLineEdit.Password)
        self.hf_api_key.setPlaceholderText('输入Hugging Face API Key（可选）')
        api_form.addRow('Hugging Face API Key:', self.hf_api_key)
        
        save_api_btn = QPushButton('保存API设置')
        save_api_btn.clicked.connect(self._save_api_settings)
        api_form.addRow(save_api_btn)
        
        layout.addWidget(api_group)
        
        layout.addStretch()
        
        return widget

    def _init_timers(self):
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_display)

    def _toggle_capture(self):
        if self.is_capturing:
            self._stop_capture()
        else:
            self._start_capture()

    def _start_capture(self):
        if self.camera_capture.start():
            self.is_capturing = True
            self.start_btn.setText('停止检测')
            
            self.video_thread = VideoThread(self.camera_capture, self.emotion_processor)
            self.video_thread.frame_ready.connect(self._on_frame_ready)
            self.video_thread.emotions_detected.connect(self._on_emotions_detected)
            self.video_thread.start()
            
            self.status_bar.showMessage('摄像头已启动')
        else:
            QMessageBox.warning(self, '错误', '无法启动摄像头')

    def _stop_capture(self):
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread = None
        
        self.camera_capture.stop()
        self.is_capturing = False
        self.start_btn.setText('开始检测')
        self.video_label.clear()
        self.video_label.setText('摄像头未开启\n点击"开始检测"开始')
        self.status_bar.showMessage('摄像头已停止')

    def _toggle_session(self):
        if self.current_session:
            self._end_session()
        else:
            self._start_session()

    def _start_session(self):
        self.current_session = self.emotion_data_manager.start_session(self.current_user['id'])
        self.session_btn.setText('结束会话记录')
        self.emotion_history = []
        self.status_bar.showMessage(f'会话已开始: {self.current_session}')

    def _end_session(self):
        if self.current_session:
            self.emotion_data_manager.end_session(self.current_session)
            self.session_btn.setText('开始会话记录')
            self.status_bar.showMessage(f'会话已结束: {self.current_session}')
            self.current_session = None
            
            QMessageBox.information(self, '会话结束', f'会话记录已保存！\n共记录 {len(self.emotion_history)} 条情绪数据')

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

    def _on_emotions_detected(self, emotions):
        if not emotions:
            return
        
        main_emotion = emotions[0]
        emotion = main_emotion['emotion']
        confidence = main_emotion['confidence']
        
        emotion_cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        
        self.current_emotion_label.setText(emotion_cn)
        self.confidence_label.setText(f'置信度: {confidence:.1f}%')
        
        predictions = main_emotion.get('predictions', {})
        for emo, data in self.emotion_bars.items():
            value = predictions.get(emo, 0)
            data['progress'].setValue(int(value))
            data['label'].setText(f'{value:.1f}%')
        
        if self.current_session:
            self.emotion_data_manager.record_emotion(
                user_id=self.current_user['id'],
                emotion_data=main_emotion,
                session_id=self.current_session
            )
            self.emotion_history.append(main_emotion)
        
        if len(self.emotion_history) % 10 == 0:
            self._update_quote(emotion)

    def _update_quote(self, emotion):
        from recommendation_engine import QuoteGenerator
        quote_gen = QuoteGenerator()
        quote_data = quote_gen.get_quote_with_context(emotion)
        self.quote_label.setText(f'{quote_data["context"]}\n\n"{quote_data["quote"]}"')

    def _update_display(self):
        pass

    def _handle_logout(self):
        reply = QMessageBox.question(
            self, '确认退出',
            '确定要退出登录吗？',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            if self.current_session:
                self._end_session()
            if self.is_capturing:
                self._stop_capture()
            self.close()

    def _refresh_statistics(self):
        range_text = self.stats_range_combo.currentText()
        days_map = {
            '今天': 1,
            '最近7天': 7,
            '最近30天': 30,
            '全部': 365
        }
        days = days_map.get(range_text, 7)
        
        stats = self.emotion_data_manager.get_emotion_statistics(
            user_id=self.current_user['id']
        )
        
        if stats and stats['total_records'] > 0:
            summary_text = f'总记录数: {stats["total_records"]}\n'
            for emotion, data in stats['statistics'].items():
                emotion_cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
                summary_text += f'{emotion_cn}: {data["count"]}次 ({data["percentage"]:.1f}%)\n'
            
            self.stats_summary_label.setText(summary_text)
            
            pie_buf = self.visualizer.create_pie_chart(stats)
            if pie_buf:
                pixmap = QPixmap()
                pixmap.loadFromData(pie_buf.getvalue())
                self.pie_chart_label.setPixmap(pixmap.scaled(
                    self.pie_chart_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                ))
            
            bar_buf = self.visualizer.create_bar_chart(stats)
            if bar_buf:
                pixmap = QPixmap()
                pixmap.loadFromData(bar_buf.getvalue())
                self.bar_chart_label.setPixmap(pixmap.scaled(
                    self.bar_chart_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                ))
            
            trend_data = self.emotion_data_manager.get_trend_analysis(
                user_id=self.current_user['id'],
                days=days
            )
            trend_buf = self.visualizer.create_trend_chart(trend_data)
            if trend_buf:
                pixmap = QPixmap()
                pixmap.loadFromData(trend_buf.getvalue())
                self.trend_chart_label.setPixmap(pixmap.scaled(
                    self.trend_chart_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                ))
        else:
            self.stats_summary_label.setText('暂无统计数据，请先进行一些情绪检测')

    def _load_history(self):
        for i in reversed(range(self.history_layout.count())):
            self.history_layout.itemAt(i).widget().setParent(None)
        
        sessions = self.emotion_data_manager.get_user_sessions(
            user_id=self.current_user['id'],
            limit=20
        )
        
        if not sessions:
            self.history_layout.addWidget(QLabel('暂无会话历史记录'))
            self.history_layout.addStretch()
            return
        
        for session in sessions:
            session_widget = QFrame()
            session_widget.setFrameStyle(QFrame.StyledPanel)
            session_layout = QVBoxLayout(session_widget)
            
            header = QHBoxLayout()
            session_id_label = QLabel(f'会话ID: {session["id"][:8]}...')
            session_id_label.setFont(QFont('Microsoft YaHei', 10, QFont.Bold))
            header.addWidget(session_id_label)
            
            time_label = QLabel(f'开始: {session["start_time"]}')
            header.addWidget(time_label)
            header.addStretch()
            
            frame_count = session.get('total_frames', 0)
            frame_label = QLabel(f'记录数: {frame_count}')
            header.addWidget(frame_label)
            
            session_layout.addLayout(header)
            
            if session.get('emotions_summary'):
                summary_text = '情绪分布: '
                for emotion, count in session['emotions_summary'].items():
                    emotion_cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
                    summary_text += f'{emotion_cn}: {count}次, '
                summary_text = summary_text.rstrip(', ')
                
                summary_label = QLabel(summary_text)
                summary_label.setStyleSheet('color: #666;')
                session_layout.addWidget(summary_label)
            
            self.history_layout.addWidget(session_widget)
        
        self.history_layout.addStretch()

    def _analyze_and_recommend(self):
        text = self.text_input.toPlainText().strip()
        
        if text:
            result = self.recommendation_engine.analyze_and_recommend(text_input=text)
        else:
            recent_emotions = self.emotion_data_manager.get_user_emotions(
                user_id=self.current_user['id'],
                limit=50
            )
            
            if recent_emotions:
                emotion_counts = {}
                for e in recent_emotions:
                    emotion = e['emotion']
                    emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
                
                dominant_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else 'neutral'
                result = self.recommendation_engine.analyze_and_recommend(
                    emotion_data={'emotion': dominant_emotion}
                )
            else:
                result = self.recommendation_engine.analyze_and_recommend(
                    emotion_data={'emotion': 'neutral'}
                )
        
        if 'emotion_based_recommendation' in result:
            rec = result['emotion_based_recommendation']
            
            quote_text = f'{rec["quote"]["context"]}\n\n"{rec["quote"]["quote"]}"'
            self.quote_result_label.setText(quote_text)
            
            music_text = ''
            for i, music in enumerate(rec['music_recommendations'], 1):
                music_text += f'{i}. {music["title"]} - {music["artist"]}\n'
                music_text += f'   风格: {music["genre"]}\n\n'
            
            if music_text:
                self.music_list.setText(music_text)
            else:
                self.music_list.setText('暂无音乐推荐')
            
            tips_text = '\n'.join(rec['tips']) if rec['tips'] else '暂无特别建议'
            self.tips_label.setText(tips_text)
        
        if 'sentiment_analysis' in result and result['sentiment_analysis']:
            sa = result['sentiment_analysis']
            sentiment_text = {
                'positive': '积极',
                'negative': '消极',
                'neutral': '中性'
            }.get(sa['sentiment'], sa['sentiment'])
            
            self.status_bar.showMessage(
                f'文本情感分析结果: {sentiment_text} (置信度: {sa["confidence"]:.1f}%)'
            )

    def _save_user_settings(self):
        display_name = self.settings_display_name.text().strip()
        email = self.settings_email.text().strip()
        
        if not display_name:
            QMessageBox.warning(self, '提示', '显示名称不能为空')
            return
        
        success = self.user_manager.update_user(
            user_id=self.current_user['id'],
            display_name=display_name,
            email=email if email else None
        )
        
        if success:
            self.current_user['display_name'] = display_name
            self.current_user['email'] = email
            QMessageBox.information(self, '成功', '用户设置已保存')
            self.status_bar.showMessage(f'欢迎, {display_name}')
        else:
            QMessageBox.warning(self, '错误', '保存失败')

    def _save_api_settings(self):
        api_key = self.hf_api_key.text().strip()
        
        if api_key:
            import os
            os.environ['HUGGINGFACE_API_KEY'] = api_key
            QMessageBox.information(self, '成功', 'API Key 已设置（本次会话有效）')
        else:
            QMessageBox.information(self, '提示', '未输入API Key，将使用备用功能')


def run_application():
    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    palette.setColor(QPalette.WindowText, Qt.black)
    palette.setColor(QPalette.Base, Qt.white)
    palette.setColor(QPalette.AlternateBase, QColor(240, 240, 240))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.black)
    palette.setColor(QPalette.Text, Qt.black)
    palette.setColor(QPalette.Button, QColor(240, 240, 240))
    palette.setColor(QPalette.ButtonText, Qt.black)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    palette.setColor(QPalette.HighlightedText, Qt.white)
    app.setPalette(palette)
    
    return app
