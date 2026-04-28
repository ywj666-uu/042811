import sys
import os
import warnings
warnings.filterwarnings('ignore')

from config import (
    BASE_DIR, APP_CONFIG, CAMERA_CONFIG, LLM_API_CONFIG,
    create_directories
)

create_directories()


def initialize_components():
    print("="*60)
    print(f"  {APP_CONFIG['name']} - {APP_CONFIG['description']}")
    print(f"  版本: {APP_CONFIG['version']}")
    print("="*60)
    print("\n正在初始化系统组件...\n")
    
    components = {}
    
    print("  [1/8] 初始化用户管理器...")
    try:
        from mood_diary import MoodDiaryManager, CheckinManager, EmotionSnapshotManager
        components['diary_manager'] = MoodDiaryManager()
        components['checkin_manager'] = CheckinManager()
        components['snapshot_manager'] = EmotionSnapshotManager()
        print("      ✓ 用户数据管理器初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['diary_manager'] = None
        components['checkin_manager'] = None
        components['snapshot_manager'] = None
    
    print("\n  [2/8] 初始化轻量级表情识别器...")
    try:
        from emotion_detector import SimpleEmotionDetector, EmotionTracker
        components['emotion_detector'] = SimpleEmotionDetector(use_tf_model=True)
        
        if components['emotion_detector'].tf_model_loaded:
            print("      ✓ TensorFlow模型已加载")
        else:
            print("      ✓ 使用简化版表情识别（基于规则）")
        
        components['emotion_tracker'] = EmotionTracker()
        print("      ✓ 情绪追踪器初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['emotion_detector'] = None
        components['emotion_tracker'] = None
    
    print("\n  [3/8] 初始化摄像头捕获器...")
    try:
        from camera_processor import CameraCapture
        components['camera_capture'] = CameraCapture()
        
        if components['camera_capture'].is_camera_available():
            print("      ✓ 摄像头可用")
        else:
            print("      ⚠ 未检测到摄像头，但其他功能仍可使用")
        
        print("      ✓ 摄像头捕获器初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['camera_capture'] = None
    
    print("\n  [4/8] 初始化多模态融合模块...")
    try:
        from multimodal_fusion import MultimodalFusion
        components['multimodal'] = MultimodalFusion()
        print("      ✓ 多模态融合模块初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['multimodal'] = None
    
    print("\n  [5/8] 初始化大模型API客户端...")
    try:
        from llm_client import LLMClient, MoodCompanion
        
        components['llm_client'] = LLMClient()
        
        if components['llm_client'].is_available():
            provider = components['llm_client'].provider
            print(f"      ✓ {LLM_API_CONFIG['providers'][provider]['name']} API已配置")
        else:
            print("      ⚠ 未配置API Key，将使用离线模式（暖心语录）")
        
        components['mood_companion'] = MoodCompanion(components['llm_client'])
        print("      ✓ 心情陪伴助手初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['llm_client'] = None
        components['mood_companion'] = None
    
    print("\n  [6/8] 检查依赖库...")
    missing_libs = []
    
    try:
        import cv2
        print(f"      ✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("      ✗ OpenCV 未安装")
        missing_libs.append('opencv-python')
    
    try:
        import PyQt5
        print("      ✓ PyQt5 已安装")
    except ImportError:
        print("      ✗ PyQt5 未安装")
        missing_libs.append('PyQt5')
    
    try:
        import numpy
        print(f"      ✓ NumPy: {numpy.__version__}")
    except ImportError:
        print("      ✗ NumPy 未安装")
        missing_libs.append('numpy')
    
    try:
        import tensorflow
        print(f"      ✓ TensorFlow: {tensorflow.__version__}")
    except ImportError:
        print("      ⚠ TensorFlow 未安装（可选，用于高精度表情识别）")
    
    try:
        import requests
        print(f"      ✓ Requests: {requests.__version__}")
    except ImportError:
        print("      ✗ Requests 未安装（用于大模型API）")
        missing_libs.append('requests')
    
    if missing_libs:
        print(f"\n      ⚠ 缺失依赖: {', '.join(missing_libs)}")
        print(f"      请运行: pip install {' '.join(missing_libs)}")
    
    print("\n  [7/8] 加载可视化模块...")
    try:
        from visualizer import EmotionVisualizer, ReportGenerator
        components['visualizer'] = EmotionVisualizer()
        components['report_generator'] = ReportGenerator()
        print("      ✓ 可视化模块初始化完成")
    except Exception as e:
        print(f"      ⚠ 初始化失败: {e}")
        components['visualizer'] = None
        components['report_generator'] = None
    
    print("\n  [8/8] 准备GUI界面...")
    try:
        from companion_gui import run_application
        components['gui_runner'] = run_application
        print("      ✓ GUI界面准备就绪")
    except Exception as e:
        print(f"      ⚠ GUI初始化失败: {e}")
        components['gui_runner'] = None
    
    print("\n" + "="*60)
    print("  系统初始化完成！")
    print("="*60)
    
    return components


def run_gui_mode(components):
    print("\n启动图形界面模式...\n")
    
    if not components.get('gui_runner'):
        print("错误: GUI模块不可用")
        return
    
    app = components['gui_runner']()
    
    from companion_gui import LoginDialog, MainWindow
    
    login_dialog = LoginDialog(components['checkin_manager'])
    
    if login_dialog.exec_() == LoginDialog.Accepted:
        current_user = login_dialog.current_user
        
        main_window = MainWindow(
            user=current_user,
            components=components
        )
        
        main_window.show()
        
        sys.exit(app.exec_())
    else:
        print("用户取消登录")
        sys.exit(0)


def run_cli_demo(components):
    print("\n" + "="*60)
    print("  命令行演示模式")
    print("="*60)
    
    print("\n可用功能演示:")
    print("  1. 情绪识别演示")
    print("  2. 心情打卡演示")
    print("  3. 多模态融合演示")
    print("  4. 暖心语录获取")
    print("  5. 启动图形界面")
    print("  0. 退出")
    
    while True:
        choice = input("\n请选择功能 (0-5): ")
        
        if choice == '0':
            print("感谢使用，再见！💕")
            break
        
        elif choice == '1':
            _demo_emotion_detection(components)
        
        elif choice == '2':
            _demo_checkin(components)
        
        elif choice == '3':
            _demo_multimodal(components)
        
        elif choice == '4':
            _demo_quotes(components)
        
        elif choice == '5':
            run_gui_mode(components)
        
        else:
            print("无效选择，请重试")


def _demo_emotion_detection(components):
    print("\n--- 情绪识别演示 ---\n")
    
    if not components.get('emotion_detector'):
        print("情绪识别模块不可用")
        return
    
    import random
    from config import EMOTION_CONFIG
    
    print("模拟情绪识别结果:")
    print("-" * 40)
    
    emotions = EMOTION_CONFIG['emotions']
    
    for i in range(5):
        emotion = random.choice(emotions)
        confidence = random.uniform(60, 95)
        
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        desc = EMOTION_CONFIG['emotion_descriptions'].get(emotion, '')
        
        print(f"\n检测结果 [{i+1}/5]:")
        print(f"  情绪: {emoji} {cn} ({confidence:.1f}%)")
        print(f"  {desc}")
        
        if components.get('multimodal'):
            mock_data = {
                'emotion': emotion,
                'confidence': confidence,
                'predictions': {e: random.uniform(0, 30) for e in emotions}
            }
            mock_data['predictions'][emotion] = confidence
            
            components['multimodal'].record_face_emotion(mock_data)


def _demo_checkin(components):
    print("\n--- 心情打卡演示 ---\n")
    
    from config import EMOTION_CONFIG
    
    print("请选择今天的心情:")
    print("-" * 40)
    
    for i, emotion in enumerate(EMOTION_CONFIG['emotions'], 1):
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        print(f"  {i}. {emoji} {cn}")
    
    print("  0. 取消")
    
    try:
        choice = int(input("\n请选择 (0-6): ")) - 1
        
        if choice == -1:
            return
        
        if 0 <= choice < len(EMOTION_CONFIG['emotions']):
            emotion = list(EMOTION_CONFIG['emotions'])[choice]
            
            note = input("添加一句打卡心语（可选，直接回车跳过）: ")
            
            emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
            cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
            
            print(f"\n✨ 打卡成功！")
            print(f"   心情: {emoji} {cn}")
            if note:
                print(f"   心语: {note}")
            
            if components.get('mood_companion'):
                from config import QUOTES_CONFIG
                import random
                quotes = QUOTES_CONFIG['by_emotion'].get(emotion, QUOTES_CONFIG['general'])
                if quotes:
                    print(f"\n💝 今日暖心语录:")
                    print(f"   {random.choice(quotes)}")
        else:
            print("无效选择")
            
    except ValueError:
        print("请输入有效数字")


def _demo_multimodal(components):
    print("\n--- 多模态融合演示 ---\n")
    
    if not components.get('multimodal'):
        print("多模态融合模块不可用")
        return
    
    print("多模态融合功能说明:")
    print("-" * 40)
    print("  结合摄像头表情识别和用户输入文本，")
    print("  更准确地理解用户的情绪状态。")
    
    text = input("\n请输入一段表达你心情的文字: ")
    
    if text:
        sentiment = components['multimodal'].record_text(text)
        
        if sentiment:
            print(f"\n文本情感分析结果:")
            print(f"  情感: {sentiment['emotion_cn']}")
            print(f"  置信度: {sentiment['confidence']:.1f}%")
            
            fused = components['multimodal'].fuse_emotions(text_input=text)
            
            print(f"\n多模态融合结果:")
            print(f"  综合情绪: {fused['emotion_emoji']} {fused['emotion_cn']}")
            print(f"  综合置信度: {fused['confidence']:.1f}%")


def _demo_quotes(components):
    print("\n--- 暖心语录获取 ---\n")
    
    from config import EMOTION_CONFIG, QUOTES_CONFIG
    import random
    
    print("请选择情绪，获取对应暖心语录:")
    print("-" * 40)
    
    for i, emotion in enumerate(EMOTION_CONFIG['emotions'], 1):
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        print(f"  {i}. {emoji} {cn}")
    
    print("  0. 随机获取")
    print("  q. 返回")
    
    choice = input("\n请选择: ")
    
    if choice.lower() == 'q':
        return
    
    try:
        if choice == '0':
            emotion = random.choice(list(EMOTION_CONFIG['emotions']))
        else:
            idx = int(choice) - 1
            emotion = list(EMOTION_CONFIG['emotions'])[idx]
        
        emoji = EMOTION_CONFIG['emotion_emojis'].get(emotion, '😐')
        cn = EMOTION_CONFIG['emotion_cn'].get(emotion, emotion)
        
        quotes = QUOTES_CONFIG['by_emotion'].get(emotion, QUOTES_CONFIG['general'])
        
        print(f"\n{emoji} 为 {cn} 准备的暖心语录:")
        print("-" * 50)
        
        for i, quote in enumerate(random.sample(quotes, min(3, len(quotes))), 1):
            print(f"\n  {i}. {quote}")
            
    except (ValueError, IndexError):
        print("无效选择")


def main():
    print("\n" + "="*60)
    print(f"  {APP_CONFIG['name']}")
    print(f"  {APP_CONFIG['description']}")
    print("="*60)
    
    components = initialize_components()
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--cli':
            run_cli_demo(components)
        elif sys.argv[1] == '--gui':
            run_gui_mode(components)
        elif sys.argv[1] == '--help':
            print("\n用法: python main.py [选项]")
            print("\n选项:")
            print("  --gui      启动图形界面模式（默认）")
            print("  --cli      启动命令行演示模式")
            print("  --help     显示此帮助信息")
        else:
            print(f"未知选项: {sys.argv[1]}")
            print("使用 --help 查看帮助信息")
    else:
        try:
            import PyQt5
            run_gui_mode(components)
        except ImportError:
            print("\n⚠ PyQt5未安装，将使用命令行模式")
            print("  如需图形界面，请安装: pip install PyQt5\n")
            run_cli_demo(components)


if __name__ == '__main__':
    main()
