import sys
import os
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import create_directories, APP_CONFIG
create_directories()


class ApplicationContext:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        
        self.core_components = {}
        self.model_components = {}
        self.services = {}
        self.controllers = {}
        self.current_user = None
    
    def initialize(self, use_tf_model=False):
        print("="*60)
        print(f"  {APP_CONFIG['name']} - {APP_CONFIG['description']}")
        print(f"  版本: {APP_CONFIG['version']}")
        print("  架构: MVC分层架构")
        print("="*60)
        print("\n正在初始化系统组件...\n")
        
        self._init_core(use_tf_model)
        self._init_models()
        self._init_services()
        self._init_controllers()
        
        print("\n" + "="*60)
        print("  系统初始化完成！")
        print("="*60)
        
        return self
    
    def _init_core(self, use_tf_model):
        print("  [1/5] 初始化核心层 (Core Layer)...")
        
        try:
            from core.emotion_engine import EmotionEngine
            self.core_components['emotion_engine'] = EmotionEngine(use_tf_model=use_tf_model)
            
            engine = self.core_components['emotion_engine']
            if engine.tf_model_loaded:
                print("      ✓ TensorFlow表情识别模型已加载")
            else:
                print("      ✓ 使用简化版表情识别（基于规则）")
            print(f"      ✓ 支持 {len(engine.get_supported_emotions())} 种情绪")
            
        except Exception as e:
            print(f"      ⚠ 情绪引擎初始化失败: {e}")
            self.core_components['emotion_engine'] = None
        
        try:
            from core.camera_capture import CameraCapture
            self.core_components['camera'] = CameraCapture()
            if self.core_components['camera'].is_available():
                print("      ✓ 摄像头可用")
            else:
                print("      ⚠ 未检测到摄像头，相关功能受限")
        except Exception as e:
            print(f"      ⚠ 摄像头初始化失败: {e}")
            self.core_components['camera'] = None
    
    def _init_models(self):
        print("\n  [2/5] 初始化数据模型层 (Model Layer)...")
        
        try:
            from models.database import DatabaseManager
            self.model_components['db_manager'] = DatabaseManager()
            print("      ✓ 数据库管理器初始化完成")
            
            from models.repositories import (
                EmotionRepository, DiaryRepository, 
                CheckinRepository, UserRepository
            )
            
            self.model_components['emotion_repo'] = EmotionRepository(self.model_components['db_manager'])
            self.model_components['diary_repo'] = DiaryRepository(self.model_components['db_manager'])
            self.model_components['checkin_repo'] = CheckinRepository(self.model_components['db_manager'])
            self.model_components['user_repo'] = UserRepository(self.model_components['db_manager'])
            
            print("      ✓ 数据仓储层初始化完成")
            
        except Exception as e:
            print(f"      ⚠ 模型层初始化失败: {e}")
    
    def _init_services(self):
        print("\n  [3/5] 初始化业务逻辑层 (Service Layer)...")
        
        try:
            from services.emotion_service import EmotionService, EmotionStatistics
            self.services['emotion_service'] = EmotionService(
                emotion_engine=self.core_components.get('emotion_engine'),
                emotion_repo=self.model_components.get('emotion_repo')
            )
            self.services['emotion_stats'] = EmotionStatistics()
            print("      ✓ 情绪服务初始化完成")
        except Exception as e:
            print(f"      ⚠ 情绪服务初始化失败: {e}")
        
        try:
            from services.diary_service import DiaryService
            self.services['diary_service'] = DiaryService(
                diary_repo=self.model_components.get('diary_repo')
            )
            print("      ✓ 日记服务初始化完成")
        except Exception as e:
            print(f"      ⚠ 日记服务初始化失败: {e}")
        
        try:
            from services.checkin_service import CheckinService
            self.services['checkin_service'] = CheckinService(
                checkin_repo=self.model_components.get('checkin_repo')
            )
            print("      ✓ 打卡服务初始化完成")
        except Exception as e:
            print(f"      ⚠ 打卡服务初始化失败: {e}")
        
        try:
            from services.multimodal_service import MultimodalFusion
            self.services['multimodal'] = MultimodalFusion()
            print("      ✓ 多模态融合服务初始化完成")
        except Exception as e:
            print(f"      ⚠ 多模态融合服务初始化失败: {e}")
    
    def _init_controllers(self):
        print("\n  [4/5] 初始化控制器层 (Controller Layer)...")
        
        try:
            from controllers.main_controller import MainController
            self.controllers['main'] = MainController(
                context=self,
                services=self.services
            )
            print("      ✓ 主控制器初始化完成")
        except Exception as e:
            print(f"      ⚠ 控制器初始化失败: {e}")
        
        try:
            from controllers.emotion_controller import EmotionController
            self.controllers['emotion'] = EmotionController(
                emotion_service=self.services.get('emotion_service'),
                emotion_engine=self.core_components.get('emotion_engine')
            )
            print("      ✓ 情绪控制器初始化完成")
        except Exception as e:
            print(f"      ⚠ 情绪控制器初始化失败: {e}")
    
    def get_core(self, name):
        return self.core_components.get(name)
    
    def get_service(self, name):
        return self.services.get(name)
    
    def get_controller(self, name):
        return self.controllers.get(name)
    
    def get_repo(self, name):
        return self.model_components.get(f'{name}_repo')


def run_tests():
    """运行独立测试（不依赖UI）"""
    print("\n" + "="*60)
    print("  运行单元测试（独立于UI）")
    print("="*60)
    
    import unittest
    from tests.test_emotion_engine import TestEmotionEngine, TestMultimodalFusion
    from tests.test_statistics import TestEmotionStatistics
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionStatistics))
    suite.addTests(loader.loadTestsFromTestCase(TestMultimodalFusion))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def run_headless_demo(context):
    """运行无界面演示模式"""
    print("\n" + "="*60)
    print("  无界面演示模式（Headless Mode）")
    print("="*60)
    
    emotion_stats = context.get_service('emotion_stats')
    multimodal = context.get_service('multimodal')
    
    if not emotion_stats or not multimodal:
        print("错误: 必要的服务不可用")
        return
    
    print("\n可用功能:")
    print("  1. 情绪统计模拟")
    print("  2. 多模态融合演示")
    print("  3. 运行单元测试")
    print("  0. 退出")
    
    while True:
        choice = input("\n请选择 (0-3): ")
        
        if choice == '0':
            print("感谢使用，再见！")
            break
        
        elif choice == '1':
            _demo_emotion_statistics(emotion_stats)
        
        elif choice == '2':
            _demo_multimodal(multimodal)
        
        elif choice == '3':
            run_tests()
        
        else:
            print("无效选择")


def _demo_emotion_statistics(emotion_stats):
    """情绪统计演示"""
    print("\n--- 情绪统计演示 ---")
    
    import random
    from config import EMOTION_CONFIG
    
    emotions = EMOTION_CONFIG['emotions']
    
    print("\n模拟情绪序列...")
    for i in range(20):
        emotion = random.choice(emotions)
        confidence = random.uniform(60, 95)
        
        record = {
            'emotion': emotion,
            'confidence': confidence,
            'predictions': {e: random.uniform(0, 30) for e in emotions}
        }
        record['predictions'][emotion] = confidence
        
        emotion_stats.record(record)
    
    print(f"\n已记录 {len(emotion_stats.get_history())} 条情绪数据")
    
    dominant = emotion_stats.get_dominant_emotion()
    if dominant:
        print(f"\n主导情绪: {dominant['emotion']} ({dominant['percentage']:.1f}%)")
    
    distribution = emotion_stats.get_distribution()
    print("\n情绪分布:")
    for emo, data in distribution.items():
        if data['count'] > 0:
            emoji = EMOTION_CONFIG['emotion_emojis'].get(emo, '😐')
            cn = EMOTION_CONFIG['emotion_cn'].get(emo, emo)
            print(f"  {emoji} {cn}: {data['count']}次 ({data['percentage']:.1f}%)")
    
    trends = emotion_stats.get_trend()
    print("\n情绪趋势:")
    for emo, trend_data in trends.items():
        if isinstance(trend_data, dict) and 'trend' in trend_data:
            emoji = EMOTION_CONFIG['emotion_emojis'].get(emo, '😐')
            print(f"  {emoji}: {trend_data['trend']}")


def _demo_multimodal(multimodal):
    """多模态融合演示"""
    print("\n--- 多模态融合演示 ---")
    
    text = input("\n请输入一段表达心情的文字: ")
    
    if text:
        result = multimodal.analyze_text(text)
        if result:
            from config import EMOTION_CONFIG
            emoji = EMOTION_CONFIG['emotion_emojis'].get(result['emotion'], '😐')
            cn = EMOTION_CONFIG['emotion_cn'].get(result['emotion'], result['emotion'])
            
            print(f"\n文本情感分析结果:")
            print(f"  情绪: {emoji} {cn}")
            print(f"  置信度: {result['confidence']:.1f}%")
            
            print("\n模拟表情信号...")
            face_data = {
                'emotion': result['emotion'],
                'confidence': 75.0,
                'predictions': result.get('predictions', {})
            }
            
            fused = multimodal.fuse(face_data=face_data, text_data=result)
            if fused:
                fused_emoji = EMOTION_CONFIG['emotion_emojis'].get(fused['emotion'], '😐')
                fused_cn = EMOTION_CONFIG['emotion_cn'].get(fused['emotion'], fused['emotion'])
                
                print(f"\n多模态融合结果:")
                print(f"  综合情绪: {fused_emoji} {fused_cn}")
                print(f"  综合置信度: {fused['confidence']:.1f}%")


def run_gui_mode(context):
    """运行GUI模式"""
    print("\n启动图形界面...")
    
    try:
        from views.main_window import MainWindow
        from PyQt5.QtWidgets import QApplication
        
        app = QApplication(sys.argv)
        
        main_controller = context.get_controller('main')
        
        window = MainWindow(context=context, controller=main_controller)
        window.show()
        
        sys.exit(app.exec_())
        
    except ImportError as e:
        print(f"PyQt5未安装: {e}")
        print("请运行: pip install PyQt5")
        return False
    except Exception as e:
        print(f"GUI启动失败: {e}")
        return False


def main():
    print("\n" + "="*60)
    print(f"  {APP_CONFIG['name']}")
    print(f"  架构: MVC分层架构 - 模块化与数据驱动")
    print("="*60)
    
    use_tf = len(sys.argv) > 1 and '--tf' in sys.argv
    
    context = ApplicationContext()
    context.initialize(use_tf_model=use_tf)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            run_tests()
            return
        
        elif sys.argv[1] == '--headless':
            run_headless_demo(context)
            return
        
        elif sys.argv[1] == '--help':
            print("\n用法: python main.py [选项]")
            print("\n选项:")
            print("  --gui       启动图形界面（默认）")
            print("  --headless  无界面演示模式")
            print("  --test      运行单元测试")
            print("  --tf        使用TensorFlow模型（如果可用）")
            print("  --help      显示此帮助")
            return
    
    try:
        import PyQt5
        run_gui_mode(context)
    except ImportError:
        print("\n⚠ PyQt5未安装，切换到无界面模式")
        run_headless_demo(context)


if __name__ == '__main__':
    main()
